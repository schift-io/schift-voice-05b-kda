"""Schift Voice Engine v2 — 48kHz VoxCPM2 + Canonical .svoice v2 + standard_17.semo.

- Base Engine: openbmb/VoxCPM2 (Apache-2.0, 48kHz AudioVAE V2, RTF ~0.26) — 100% frozen
- Emotion & Prosody: DisentangledEmoInjector (9M FP32, zero-init at neutral)
- Voice Pack (.svoice v2): pickle-free JSON + SHA-256 holding AudioVAE V2 3s latents [64, T]
- Emotion Pack (.semo v1): pickle-free JSON + SHA-256 holding standard-17 + neutral baseline
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pack_format import SVoiceCrossBridge, load_semo, load_svoice_bridge, load_svoice_v2, save_svoice_v2


class DisentangledEmoInjector(nn.Module):
    """Pure Emotion-Only Residual Injector (9M FP32, zero-init at neutral)."""

    def __init__(self, d_in: int = 2048, d_model: int = 2048):
        super().__init__()
        self.emo_prefix = nn.Linear(d_in, d_model, bias=False, dtype=torch.float32)
        self.prefix_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        self.proj_e = nn.Linear(d_in, d_model, bias=False, dtype=torch.float32)
        self.out_e = nn.Linear(d_model, d_model, bias=False, dtype=torch.float32)
        self.gate_e = nn.Linear(d_model, 1, bias=True, dtype=torch.float32)

    def make_emo_prefix(self, e_diff: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (self.emo_prefix(e_diff.float()) * self.prefix_scale).unsqueeze(1).to(dtype)

    def inject_dit(self, dit_h: torch.Tensor, e_diff: torch.Tensor, audio_mask: torch.Tensor) -> torch.Tensor:
        bf = dit_h.float()
        r = bf * torch.rsqrt(bf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ae = torch.sigmoid(self.gate_e(r))
        de = self.out_e(self.proj_e(e_diff.float())).unsqueeze(1)
        return (bf + audio_mask.float() * (ae * de)).to(dit_h.dtype)


class SchiftVoiceVoxCPM2:
    """Drop-in 48kHz Expressive Voice Runtime using frozen VoxCPM2 + DisentangledEmoInjector."""

    def __init__(
        self,
        voxcpm2_dir: str | Path,
        emo_injector_ckpt: str | Path | None = None,
        semo_path: str | Path | None = None,
        bridge_ckpt: str | Path | None = None,
        device: str = "cuda:0",
    ):
        from voxcpm import VoxCPM

        self.vcpm = VoxCPM.from_pretrained(str(voxcpm2_dir), load_denoiser=False, optimize=False)
        self.model = self.vcpm.tts_model.eval()
        self.device = self.model.device

        self.emo_inj: DisentangledEmoInjector | None = None
        if emo_injector_ckpt is not None:
            self.emo_inj = DisentangledEmoInjector(2048, 2048).to(self.device).eval()
            sd = torch.load(str(emo_injector_ckpt), map_location=self.device, weights_only=False)
            self.emo_inj.load_state_dict(sd["emo_inj"], strict=True)

        self.bridge: SVoiceCrossBridge | None = None
        resolved_bridge = Path(bridge_ckpt) if bridge_ckpt is not None else None
        if resolved_bridge is None and emo_injector_ckpt is not None:
            cand = Path(emo_injector_ckpt).parent / "svoice_v1_v2_bridge.pt"
            if cand.exists():
                resolved_bridge = cand
        if resolved_bridge is not None and resolved_bridge.exists():
            self.bridge = load_svoice_bridge(resolved_bridge, device=str(self.device))

        self.emo_diffs: dict[str, torch.Tensor] = {}
        if semo_path is not None:
            self.load_emotion_bank(semo_path)

    def load_emotion_bank(self, semo_path: str | Path) -> None:
        emo_bank, _ = load_semo(semo_path)
        neu_mean = emo_bank["neutral"].float().mean(dim=1).squeeze(0)
        self.emo_diffs = {k: (v.float().mean(dim=1).squeeze(0) - neu_mean) for k, v in emo_bank.items()}

    @torch.inference_mode()
    def create_svoice_v2(
        self,
        wav_path: str | Path,
        out_path: str | Path,
        *,
        name: str,
        max_sec: float = 3.0,
        license_name: str = "Apache-2.0",
    ) -> Path:
        import librosa

        w16, _ = librosa.load(str(wav_path), sr=16000, mono=True)
        w16 = w16[: int(16000 * max_sec)]
        x16 = torch.from_numpy(w16).float().view(1, 1, -1).to(self.device)
        z = self.model.audio_vae.encode(x16, 16000)[0].cpu()  # [64, T_25hz]
        xv = self.bridge.v2_to_v1(z) if self.bridge is not None else None
        return save_svoice_v2(out_path, z, name=name, license_name=license_name, x_vector=xv)

    @torch.inference_mode()
    def synthesize(
        self,
        text: str,
        *,
        svoice_path: str | Path,
        semo_path: str | Path | None = None,
        emotion: str = "neutral",
        intensity: float = 1.5,
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
        max_len: int = 250,
    ) -> tuple[np.ndarray, int]:
        if semo_path is not None and not self.emo_diffs:
            self.load_emotion_bank(semo_path)
        if self.emo_inj is None:
            raise RuntimeError("emo_injector_ckpt must be provided before calling synthesize().")
        if emotion not in self.emo_diffs:
            raise KeyError(f"Unknown emotion '{emotion}'. Available: {sorted(self.emo_diffs.keys())}")

        model = self.model
        dtype = model._dtype()
        dev = self.device
        P = model.patch_size

        z_ref, _ = load_svoice_v2(svoice_path, bridge=self.bridge)  # [64, T_25hz] (v2 native or v1 via bridge)
        z_t = z_ref.float().transpose(0, 1)
        rem = z_t.shape[0] % P
        if rem != 0:
            z_t = F.pad(z_t, (0, 0, 0, P - rem))
        ref_feat = z_t.view(z_t.shape[0] // P, P, 64).to(dev)
        rt, rf, rtm, ram = model._make_ref_prefix(ref_feat, dev)
        nr = rt.shape[0]

        tids = torch.LongTensor(model.text_tokenizer(text) + [model.audio_start_token]).to(dev)
        nt = tids.shape[0]
        scale_emb = getattr(model.config.lm_config, "scale_emb", 1.0) if getattr(model.config.lm_config, "use_mup", False) else 1.0
        r_te = model.base_lm.embed_tokens(rt.unsqueeze(0)) * scale_emb
        r_fe = model.enc_to_lm_proj(model.feat_encoder(rf.unsqueeze(0).to(dtype)))
        t_te = model.base_lm.embed_tokens(tids.unsqueeze(0)) * scale_emb

        ef = self.emo_diffs[emotion].to(dev).view(1, 2048) * float(intensity)
        e_tok = self.emo_inj.make_emo_prefix(ef, dtype)

        r_comb = rtm.to(dtype).view(1, nr, 1) * r_te + ram.to(dtype).view(1, nr, 1) * r_fe
        comb = torch.cat([r_comb, e_tok, t_te], dim=1)
        tmask = torch.cat([rtm.to(dtype).view(1, nr), torch.ones((1, 1 + nt), device=dev, dtype=dtype)], dim=1)
        amask = torch.cat([ram.to(dtype).view(1, nr), torch.zeros((1, 1 + nt), device=dev, dtype=dtype)], dim=1)
        fembed = torch.cat([r_fe, torch.zeros((1, 1 + nt, r_fe.shape[-1]), device=dev, dtype=dtype)], dim=1)

        enc_out, kv = model.base_lm(inputs_embeds=comb, is_causal=True)
        model.base_lm.kv_cache.fill_caches(kv)
        enc_out = model.fsq_layer(enc_out.to(dtype)) * amask.unsqueeze(-1) + enc_out.to(dtype) * tmask.unsqueeze(-1)
        lm_hidden = enc_out[:, -1, :]

        res_in = model.fusion_concat_proj(torch.cat((enc_out, amask.unsqueeze(-1) * fembed), dim=-1))
        res_out, rkv = model.residual_lm(inputs_embeds=res_in, is_causal=True)
        model.residual_lm.kv_cache.fill_caches(rkv)
        res_hidden = res_out.to(dtype)[:, -1, :]

        prefix_feat_cond = torch.zeros((1, P, model.audio_vae.latent_dim), device=dev, dtype=dtype)
        smask = torch.ones((1, 1, 1), device=dev, dtype=torch.float32)
        pred_seq = []

        for step in range(max_len):
            dh = torch.cat((model.lm_to_dit_proj(lm_hidden), model.res_to_dit_proj(res_hidden)), dim=-1)
            dh = self.emo_inj.inject_dit(dh.unsqueeze(1), ef, smask).squeeze(1)
            pf = model.feat_decoder(
                mu=dh,
                patch_size=P,
                cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                n_timesteps=inference_timesteps,
                cfg_value=cfg_value,
            ).transpose(1, 2)
            pred_seq.append(pf)
            prefix_feat_cond = pf
            if step >= 4 and model.stop_head(model.stop_actn(model.stop_proj(lm_hidden))).argmax(dim=-1)[0].item() == 1:
                break
            ce = model.enc_to_lm_proj(model.feat_encoder(pf.unsqueeze(1)))[:, 0, :]
            lm_h = model.fsq_layer(model.base_lm.forward_step(ce, torch.tensor([model.base_lm.kv_cache.step()], device=dev)).clone().to(dtype))
            res_h = model.residual_lm.forward_step(
                model.fusion_concat_proj(torch.cat((lm_h, ce), dim=-1)),
                torch.tensor([model.residual_lm.kv_cache.step()], device=dev),
            ).clone()
            lm_hidden, res_hidden = lm_h, res_h.to(dtype)

        lat = torch.cat(pred_seq, dim=1)
        wav48 = model.audio_vae.decode(lat.transpose(1, 2).float())[0, 0].cpu().numpy()
        return np.asarray(wav48, dtype=np.float32), 48000
