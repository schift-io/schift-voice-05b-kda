"""Public Kimi Delta Attention (KDA) Layer with automatic Triton acceleration on CUDA
and exact PyTorch fallback on Apple MPS / CPU.

Recurrence (O(1) state S in R^{B x H x d_k x d_v}):
    S_t = S_{t-1} * alpha_t[:, :, :, None] + beta_t * k_t (v_t - S_decayed^T k_t)^T
    o_t = S_t^T q_t
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _kda_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, B_ptr, M_ptr,
        S0_ptr, O_ptr, S_out_ptr,
        T, H,
        stride_q_b, stride_q_t, stride_q_h, stride_q_d,
        stride_b_b, stride_b_t, stride_b_h,
        stride_m_b, stride_m_t,
        stride_s_b, stride_s_h, stride_s_k, stride_s_v,
        HAS_MASK: tl.constexpr,
        HAS_S0: tl.constexpr,
        SAVE_FINAL: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_k = tl.arange(0, BLOCK_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)

        if HAS_S0:
            s_ptrs = S0_ptr + b * stride_s_b + h * stride_s_h + offs_k[:, None] * stride_s_k + offs_v[None, :] * stride_s_v
            S = tl.load(s_ptrs).to(tl.float32)
        else:
            S = tl.zeros([BLOCK_K, BLOCK_V], dtype=tl.float32)

        q_base = Q_ptr + b * stride_q_b + h * stride_q_h
        k_base = K_ptr + b * stride_q_b + h * stride_q_h
        v_base = V_ptr + b * stride_q_b + h * stride_q_h
        a_base = A_ptr + b * stride_q_b + h * stride_q_h
        o_base = O_ptr + b * stride_q_b + h * stride_q_h
        beta_base = B_ptr + b * stride_b_b + h * stride_b_h

        for t in range(T):
            qt = tl.load(q_base + t * stride_q_t + offs_k * stride_q_d).to(tl.float32)
            kt = tl.load(k_base + t * stride_q_t + offs_k * stride_q_d).to(tl.float32)
            vt = tl.load(v_base + t * stride_q_t + offs_v * stride_q_d).to(tl.float32)
            at = tl.load(a_base + t * stride_q_t + offs_k * stride_q_d).to(tl.float32)
            bt = tl.load(beta_base + t * stride_b_t).to(tl.float32)

            S_dec = S * at[:, None]
            v_pred = tl.sum(S_dec * kt[:, None], axis=0)
            delta = bt * (vt - v_pred)
            S_new = S_dec + kt[:, None] * delta[None, :]

            if HAS_MASK:
                mt = tl.load(M_ptr + b * stride_m_b + t * stride_m_t).to(tl.float32)
                S = mt * S_new + (1.0 - mt) * S
            else:
                S = S_new

            ot = tl.sum(S * qt[:, None], axis=0)
            tl.store(o_base + t * stride_q_t + offs_v * stride_q_d, ot)

        if SAVE_FINAL:
            so_ptrs = S_out_ptr + b * stride_s_b + h * stride_s_h + offs_k[:, None] * stride_s_k + offs_v[None, :] * stride_s_v
            tl.store(so_ptrs, S)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(dtype)


class CompactSwiGLU(nn.Module):
    def __init__(self, hidden_size: int = 1024, intermediate_size: int = 3072):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class KimiDeltaAttention(nn.Module):
    """Gated Delta Rule Linear Attention with channel-wise decay and O(1) recurrent cache."""

    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 8,
        head_dim: int = 128,
        conv_size: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.conv_size = conv_size

        self.q_proj = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.alpha_proj = nn.Linear(hidden_size, self.inner_dim, bias=True)
        self.beta_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.g_proj = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, hidden_size, bias=False)

        self.q_conv = nn.Conv1d(self.inner_dim, self.inner_dim, kernel_size=conv_size, groups=self.inner_dim, bias=False)
        self.k_conv = nn.Conv1d(self.inner_dim, self.inner_dim, kernel_size=conv_size, groups=self.inner_dim, bias=False)
        self.v_conv = nn.Conv1d(self.inner_dim, self.inner_dim, kernel_size=conv_size, groups=self.inner_dim, bias=False)

        self.head_norm = RMSNorm(head_dim, eps=1e-5)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)
        self._kda_state: dict[str, torch.Tensor] | None = None

    def reset_cache(self) -> None:
        self._kda_state = None

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d, prev_buf: torch.Tensor | None):
        xt = x.transpose(1, 2)
        padded = F.pad(xt, (self.conv_size - 1, 0)) if prev_buf is None else torch.cat([prev_buf, xt], dim=-1)
        new_buf = padded[:, :, -(self.conv_size - 1) :].detach()
        return F.silu(conv(padded).transpose(1, 2)), new_buf

    def _recurrence_pytorch(self, q, k, v, alpha, beta, token_mask, S0):
        B, T, H, D = q.shape
        S = S0 if S0 is not None else torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
        outs = []
        for t in range(T):
            qt, kt, vt, at = q[:, t], k[:, t], v[:, t], alpha[:, t]
            bt = beta[:, t].unsqueeze(-1)
            S_dec = S * at.unsqueeze(-1)
            v_pred = torch.einsum("bhkv,bhk->bhv", S_dec, kt)
            delta = bt * (vt - v_pred)
            S_new = S_dec + torch.einsum("bhk,bhv->bhkv", kt, delta)
            if token_mask is not None:
                mt = token_mask[:, t].view(B, 1, 1, 1).float()
                S = mt * S_new + (1.0 - mt) * S
            else:
                S = S_new
            outs.append(torch.einsum("bhkv,bhk->bhv", S, qt))
        return torch.stack(outs, dim=1), S

    def _recurrence_triton(self, q, k, v, alpha, beta, token_mask, S0, save_final: bool):
        q = q.contiguous().float()
        k = k.contiguous().float()
        v = v.contiguous().float()
        alpha = alpha.contiguous().float()
        beta = beta.contiguous().float()
        B, T, H, D = q.shape
        O = torch.empty_like(v)
        has_mask = token_mask is not None
        has_s0 = S0 is not None
        m_ptr = token_mask.contiguous().float() if has_mask else torch.empty(1, device=q.device)
        s0_ptr = S0.contiguous().float() if has_s0 else torch.empty(1, device=q.device)
        s_out = torch.empty((B, H, D, D), device=q.device, dtype=torch.float32) if save_final else torch.empty(1, device=q.device)

        grid = (B * H, D // 32)
        _kda_fwd_kernel[grid](
            q, k, v, alpha, beta, m_ptr,
            s0_ptr, O, s_out,
            T, H,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            beta.stride(0), beta.stride(1), beta.stride(2),
            m_ptr.stride(0) if has_mask else 0, m_ptr.stride(1) if has_mask else 0,
            s0_ptr.stride(0) if has_s0 else (s_out.stride(0) if save_final else 0),
            s0_ptr.stride(1) if has_s0 else (s_out.stride(1) if save_final else 0),
            s0_ptr.stride(2) if has_s0 else (s_out.stride(2) if save_final else 0),
            s0_ptr.stride(3) if has_s0 else (s_out.stride(3) if save_final else 0),
            HAS_MASK=has_mask, HAS_S0=has_s0, SAVE_FINAL=save_final,
            BLOCK_K=128, BLOCK_V=32,
        )
        return O, (s_out if save_final else None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        B, T, _ = hidden_states.shape
        dtype = hidden_states.dtype

        if use_cache and T == 1 and self._kda_state is not None and self._kda_state["S"].shape[0] == B:
            S0 = self._kda_state["S"]
            q_buf, k_buf, v_buf = self._kda_state["q_buf"], self._kda_state["k_buf"], self._kda_state["v_buf"]
        else:
            S0 = None
            q_buf = k_buf = v_buf = None

        q, q_buf_new = self._causal_conv(self.q_proj(hidden_states), self.q_conv, q_buf)
        k, k_buf_new = self._causal_conv(self.k_proj(hidden_states), self.k_conv, k_buf)
        v, v_buf_new = self._causal_conv(self.v_proj(hidden_states), self.v_conv, v_buf)

        q = F.normalize(q.view(B, T, self.num_heads, self.head_dim).float(), p=2, dim=-1)
        k = F.normalize(k.view(B, T, self.num_heads, self.head_dim).float(), p=2, dim=-1)
        v = v.view(B, T, self.num_heads, self.head_dim).float()
        alpha = torch.sigmoid(self.alpha_proj(hidden_states).float()).view(B, T, self.num_heads, self.head_dim)
        beta = torch.sigmoid(self.beta_proj(hidden_states).float()).view(B, T, self.num_heads)
        gate = F.silu(self.g_proj(hidden_states))

        if _HAS_TRITON and hidden_states.is_cuda and self.head_dim == 128 and not torch.is_grad_enabled():
            out, S_new = self._recurrence_triton(q, k, v, alpha, beta, token_mask, S0, save_final=use_cache)
        else:
            out, S_new = self._recurrence_pytorch(q, k, v, alpha, beta, token_mask, S0)

        if use_cache:
            self._kda_state = {
                "S": S_new.detach(),
                "q_buf": q_buf_new,
                "k_buf": k_buf_new,
                "v_buf": v_buf_new,
            }

        out = self.head_norm(out).to(dtype).reshape(B, T, self.inner_dim)
        return self.o_proj(out * gate)


class KDAHybridLayer(nn.Module):
    """Drop-in KDA + SwiGLU layer replacing upper acoustic render layers (L18..L25 -> 4 KDA)."""

    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 8,
        head_dim: int = 128,
        ffn_intermediate: int = 3072,
        conv_size: int = 4,
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps=1e-5)
        self.self_attn = KimiDeltaAttention(hidden_size, num_heads, head_dim, conv_size)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=1e-5)
        self.mlp = CompactSwiGLU(hidden_size, ffn_intermediate)

    def reset_cache(self) -> None:
        self.self_attn.reset_cache()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        token_mask = None
        if attention_mask is not None and hidden_states.shape[1] > 1:
            if attention_mask.ndim == 2:
                token_mask = (attention_mask > 0).to(hidden_states.device)
            elif attention_mask.ndim == 4:
                diag = torch.diagonal(attention_mask[:, 0], dim1=-2, dim2=-1)
                token_mask = (diag == 0).to(hidden_states.device)

        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states), token_mask=token_mask, use_cache=use_cache)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h
