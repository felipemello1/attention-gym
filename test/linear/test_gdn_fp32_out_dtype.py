import pytest
import torch
import torch.nn.functional as F

from attn_gym import backends
from attn_gym.linear.gdn import chunk_gdn


def _make_inputs(
    batch: int,
    tokens: int,
    key_heads: int,
    value_heads: int,
    dim: int,
    dtype: torch.dtype,
    device: str = "cuda",
):
    torch.manual_seed(0)
    q = F.normalize(torch.randn(batch, tokens, key_heads, dim, device=device), dim=-1).to(dtype).requires_grad_(True)
    k = F.normalize(torch.randn(batch, tokens, key_heads, dim, device=device), dim=-1).to(dtype).requires_grad_(True)
    v = (torch.randn(batch, tokens, value_heads, dim, device=device) * 0.5).to(dtype).requires_grad_(True)
    gate = (-F.softplus(torch.randn(batch, tokens, value_heads, device=device) - 1.5)).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(batch, tokens, value_heads, device=device)).requires_grad_(True)
    return q, k, v, gate, beta


def test_chunk_gdn_reference_and_validation_cpu():
    """Reference path returns unrounded fp32 output and invalid out_dtype raises on CPU."""
    q, k, v, gate, beta = _make_inputs(1, 32, 2, 4, 32, torch.float16, device="cpu")
    out_native, _ = chunk_gdn(q, k, v, gate, beta, impl="reference")
    out_fp32, _ = chunk_gdn(q, k, v, gate, beta, impl="reference", out_dtype=torch.float32)
    assert out_fp32.dtype == torch.float32
    assert torch.equal(out_fp32.half(), out_native)
    assert not torch.equal(out_fp32, out_fp32.half().float())

    with pytest.raises(ValueError, match="Unsupported out_dtype"):
        chunk_gdn(q, k, v, gate, beta, impl="reference", out_dtype=torch.bfloat16)


def test_chunk_gdn_external_backend_documented_signature_cpu(monkeypatch):
    """Default out_dtype=None does not pass out_dtype to external device backends."""
    monkeypatch.setattr(backends, "_HANDLERS", {})
    called = []

    def documented_handler(
        q, k, v, gate, beta, initial_state, *, cu_seqlens, scale, output_final_state, kernel_options
    ):
        del k, gate, beta, initial_state, cu_seqlens, scale, output_final_state, kernel_options
        called.append(True)
        return torch.zeros_like(v), None

    backends.register_device_backend("chunk_gdn", "cpu", documented_handler)
    q, k, v, gate, beta = _make_inputs(1, 16, 2, 4, 16, torch.float16, device="cpu")
    out, state = chunk_gdn(q.detach(), k.detach(), v.detach(), gate.detach(), beta.detach())
    assert called == [True]
    assert out.dtype == torch.float16 and state is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("output_final_state", [False, True])
def test_chunk_gdn_fp32_out_dtype(dtype, dim, packed, output_final_state):
    """Triton chunk_gdn skips only the final output cast and matches native backward."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    q, k, v, gate, beta = _make_inputs(1, 256, 2, 4, dim, dtype)
    cu_seqlens = torch.tensor([0, 96, 256], device="cuda", dtype=torch.int32) if packed else None

    out_native, st_native = chunk_gdn(
        q, k, v, gate, beta,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
        kernel_options={"backend": "fused", "autotune": False},
    )
    out_fp32, st_fp32 = chunk_gdn(
        q, k, v, gate, beta,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
        out_dtype=torch.float32,
        kernel_options={"backend": "auto", "autotune": False},
    )
    assert out_fp32.dtype == torch.float32
    assert torch.equal(out_fp32.to(dtype), out_native)
    assert not torch.equal(out_fp32, out_fp32.to(dtype).float())
    if output_final_state:
        assert st_fp32 is not None and st_fp32.dtype == torch.float32
        assert torch.equal(st_fp32, st_native)

    dout = torch.randn_like(out_fp32)
    grads_fp32 = torch.autograd.grad(out_fp32, (q, k, v, gate, beta), dout)
    grads_nat = torch.autograd.grad(out_native, (q, k, v, gate, beta), dout.to(dtype))
    for g32, gn in zip(grads_fp32, grads_nat):
        assert g32.dtype == gn.dtype
        torch.testing.assert_close(g32, gn, atol=1e-5, rtol=1e-5)


def test_chunk_gdn_fp32_out_batched_non_multiple_and_compile():
    """out_dtype=torch.float32 works with pack_dense_batch (B>1, T%64!=0) and torch.compile."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    q, k, v, gate, beta = _make_inputs(2, 100, 2, 4, 64, torch.float16)

    @torch.compile(fullgraph=True)
    def fn(q, k, v, gate, beta):
        out, _ = chunk_gdn(
            q, k, v, gate, beta,
            out_dtype=torch.float32,
            kernel_options={"backend": "fused", "autotune": False},
        )
        return out

    out_compiled = fn(q, k, v, gate, beta)
    out_native, _ = chunk_gdn(
        q, k, v, gate, beta, kernel_options={"backend": "fused", "autotune": False}
    )
    assert out_compiled.dtype == torch.float32
    assert torch.equal(out_compiled.half(), out_native)


def test_chunk_gdn_warpdrive_fp32_raises():
    """Explicit backend='warpdrive' with out_dtype=torch.float32 raises NotImplementedError."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    q, k, v, gate, beta = _make_inputs(1, 128, 2, 4, 64, torch.float16)
    with pytest.raises(NotImplementedError, match="warpdrive"):
        chunk_gdn(q, k, v, gate, beta, out_dtype=torch.float32, kernel_options={"backend": "warpdrive"})
