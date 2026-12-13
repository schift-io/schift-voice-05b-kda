"""FP32 Token-Gated Emotion & Speaker Residual Injector placed right after L05.

Formula (audio prediction positions only via audio_mask m_t in {0, 1}):
    r_t = RMSNorm(b_t.float())
    a_e = sigmoid(gate_e(r_t))
    a_s = sigmoid(gate_s(r_t))
    z_t = b_t + m_t * (a_e * out_e(u_e) + a_s * out_s(u_s))
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rms_norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class TokenGatedResidualInjector(nn.Module):
    def __init__(self, d_in: int = 2048, d_model: int = 1024, device="cpu"):
        super().__init__()
        self.proj_e = nn.Linear(d_in, d_model, bias=False, device=device, dtype=torch.float32)
        self.proj_s = nn.Linear(d_in, d_model, bias=False, device=device, dtype=torch.float32)
        self.out_e = nn.Linear(d_model, d_model, bias=False, device=device, dtype=torch.float32)
        self.out_s = nn.Linear(d_model, d_model, bias=False, device=device, dtype=torch.float32)
        self.gate_e = nn.Linear(d_model, 1, bias=True, device=device, dtype=torch.float32)
        self.gate_s = nn.Linear(d_model, 1, bias=True, device=device, dtype=torch.float32)

        nn.init.xavier_uniform_(self.proj_e.weight)
        nn.init.xavier_uniform_(self.proj_s.weight)
        nn.init.zeros_(self.out_e.weight)
        nn.init.zeros_(self.out_s.weight)
        nn.init.normal_(self.gate_e.weight, std=1e-3)
        nn.init.zeros_(self.gate_e.bias)
        nn.init.normal_(self.gate_s.weight, std=1e-3)
        nn.init.zeros_(self.gate_s.bias)

    def compute_cond(
        self,
        emo_seq_2048: torch.Tensor,
        neu_seq_2048: torch.Tensor,
        spk_2048: torch.Tensor,
        intensity: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_diff = (emo_seq_2048.float().mean(dim=1) - neu_seq_2048.float().mean(dim=1)) * float(intensity)
        s_norm = F.normalize(spk_2048.float().view(1, -1), dim=-1)
        return self.proj_e(e_diff), self.proj_s(s_norm)

    def forward(
        self,
        base: torch.Tensor,
        u_e: torch.Tensor,
        u_s: torch.Tensor,
        audio_mask: torch.Tensor,
    ) -> torch.Tensor:
        b_f = base.float()
        r = _rms_norm_fp32(b_f)
        ae = torch.sigmoid(self.gate_e(r))
        as_ = torch.sigmoid(self.gate_s(r))
        de = self.out_e(u_e).unsqueeze(1)
        ds = self.out_s(u_s).unsqueeze(1)
        delta = audio_mask.float() * (ae * de + as_ * ds)
        return (b_f + delta).to(base.dtype)
