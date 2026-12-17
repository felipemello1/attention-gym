import pytest
import torch
import torch.nn.functional as F

from attn_gym.linear.gdn import chunk_gdn


def _make_inputs(batch: int, tokens: int, key_heads: int, value_heads: int, dim: int, dtype: torch.dtype):
    torch.manual_seed(0)
    q = F.normalize(torch.randn(batch, tokens, key_heads, dim, device="cuda"), dim=-1).to(dtype).requires_grad_(True)
    k = F.normalize(torch.randn(batch, tokens, key_heads, dim, device="cuda"), dim=-1).to(dtype).requires_grad_(True)
    v = (torch.randn(batch, tokens, value_heads, dim, device="cuda") * 0.5).to(dtype).requires_grad_(True)
    gate = (-F.softplus(torch.randn(batch, tokens, value_heads, device="cuda") - 1.5)).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(batch, tokens, value_heads, device="cuda")).requires_grad_(True)
    return q, k, v, gate, beta


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("output_final_state", [False, True])
def test_chunk_gdn_fp32_out_dtype(dtype, dim, packed, output_final_state):
    """Triton chunk_gdn writes FP32 output directly and supports backward."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    q, k, v, gate, beta = _make_inputs(1, 256, 2, 4, dim, dtype)
    cu_seqlens = torch.tensor([0, 96, 256], device="cuda", dtype=torch.int32) if packed else None

    out_ref, _ = chunk_gdn(
        q.detach(), k.detach(), v.detach(), gate.detach(), beta.detach(),
        cu_seqlens=cu_seqlens, impl="reference", out_dtype=torch.float32,
    )
    assert out_ref.dtype == torch.float32

    out_native, _ = chunk_gdn(
        q.detach(), k.detach(), v.detach(), gate.detach(), beta.detach(),
        cu_seqlens=cu_seqlens, kernel_options={"backend": "fused", "autotune": False},
    )
    out_fp32, final_state = chunk_gdn(
        q, k, v, gate, beta,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
        out_dtype=torch.float32,
        kernel_options={"backend": "auto", "autotune": False},
    )
    assert out_fp32.dtype == torch.float32
    assert torch.isfinite(out_fp32).all()
    if output_final_state:
        assert final_state is not None and final_state.dtype == torch.float32

    err_native = (out_native.float() - out_ref).abs().max().item()
    err_fp32 = (out_fp32 - out_ref).abs().max().item()
    assert err_fp32 <= err_native

    loss = out_fp32.square().mean()
    if final_state is not None:
        loss = loss + final_state.square().mean()
    grads = torch.autograd.grad(loss, (q, k, v, gate, beta))
    assert all(torch.isfinite(g).all() for g in grads)
    assert grads[0].dtype == dtype and grads[1].dtype == dtype and grads[2].dtype == dtype


def test_chunk_gdn_out_dtype_errors():
    """Unsupported out_dtype and explicit warpdrive+fp32 fail loudly."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    q, k, v, gate, beta = _make_inputs(1, 128, 2, 4, 64, torch.float16)
    with pytest.raises(ValueError, match="Unsupported out_dtype"):
        chunk_gdn(q, k, v, gate, beta, out_dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="warpdrive"):
        chunk_gdn(q, k, v, gate, beta, out_dtype=torch.float32, kernel_options={"backend": "warpdrive"})
