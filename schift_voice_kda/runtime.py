"""Schift-Voice-0.5B-KDA 1-Pass KO/EN/JA Inference Runtime (0.495B Active Talker).

Architecture:
  - L00..L05 Softmax (Shared Multilingual Core)
  - FP32 Token-Gated Residual Injector (L05 boundary, audio positions only)
  - L06..L10 Softmax (Shared Multilingual Trunk)
  - L11..L17 Softmax (Pluggable Language Pack: ko / en / ja)
  - L18..L25 4x KDAHybridLayer (O(1) recurrent state, -62.9M saved)
  - L26..L27 Softmax (Final Codec Readout)
  - 2L CodePredictor (-47.2M saved, 2.5x faster c1..c15)
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .injector import TokenGatedResidualInjector
from .kda import KDAHybridLayer
from .pack_format import SVoiceCrossBridge, load_semo, load_svoice, load_svoice_bridge

LangCode = Literal["ko", "en", "ja"]
LANG_MAP: dict[LangCode, str] = {"ko": "korean", "en": "english", "ja": "japanese"}


def _merge_pack(layers, pack_orig_sd: dict, pack_v2_sd: dict, device: str, dtype: torch.dtype):
    for li in range(12, 28):
        blk = layers[li]
        for sub_name in ("self_attn", "mlp"):
            sub = getattr(blk, sub_name)
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                ka = f"model.layers.{li}.{sub_name}.{pname}.lora_A"
                kb = f"model.layers.{li}.{sub_name}.{pname}.lora_B"
                if ka in pack_orig_sd and kb in pack_orig_sd:
                    lin = getattr(sub, pname)
                    A = pack_orig_sd[ka].to(device, dtype=torch.float32)
                    B = pack_orig_sd[kb].to(device, dtype=torch.float32)
                    lin.weight.data = (lin.weight.data.float() + (64.0 / A.shape[0]) * (B @ A)).to(dtype)
    for li in range(11, 28):
        blk = layers[li]
        for sub_name in ("self_attn", "mlp"):
            sub = getattr(blk, sub_name)
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                ka = f"model.layers.{li}.{sub_name}.{pname}.lora_A"
                kb = f"model.layers.{li}.{sub_name}.{pname}.lora_B"
                if ka in pack_v2_sd and kb in pack_v2_sd:
                    lin = getattr(sub, pname)
                    A = pack_v2_sd[ka].to(device, dtype=torch.float32)
                    B = pack_v2_sd[kb].to(device, dtype=torch.float32)
                    lin.weight.data = (lin.weight.data.float() + (32.0 / A.shape[0]) * (B @ A)).to(dtype)


class SchiftVoiceKDA:
    def __init__(
        self,
        bundle_dir: str | Path,
        base_model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        compile_model: bool = False,
        bridge_ckpt: str | Path | None = None,
    ):
        self.bundle_dir = Path(bundle_dir)
        self.device = device or ("cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.dtype = dtype

        self.bridge: SVoiceCrossBridge | None = None
        cand_bridge = Path(bridge_ckpt) if bridge_ckpt is not None else (self.bundle_dir / "svoice_v1_v2_bridge.pt")
        if cand_bridge.exists():
            self.bridge = load_svoice_bridge(cand_bridge, device=self.device)

        from qwen_tts import Qwen3TTSModel

        self.model = Qwen3TTSModel.from_pretrained(base_model_id, device_map=self.device, dtype=self.dtype)
        self.talker = self.model.model.talker
        self.cfg = self.model.model.config
        self.tc = self.cfg.talker_config

        sh = torch.load(self.bundle_dir / "shared_bridges.pt", map_location=self.device, weights_only=False)
        self.spk06_norm = float(sh["spk06_norm"])
        self.voice_bridge = nn.Linear(2048, self.tc.hidden_size, bias=False, device=self.device, dtype=self.dtype)
        self.emo_bridge = nn.Linear(2048, self.tc.hidden_size, bias=False, device=self.device, dtype=self.dtype)
        self.voice_bridge.load_state_dict(sh["voice_bridge"])
        self.emo_bridge.load_state_dict(sh["emo_bridge"])
        self.voice_bridge.eval()
        self.emo_bridge.eval()

        self.injector = TokenGatedResidualInjector(2048, self.tc.hidden_size, device=self.device)
        inj_sd = torch.load(self.bundle_dir / "shared_injector_v2.pt", map_location=self.device, weights_only=False)["injector"]
        self.injector.load_state_dict(inj_sd)
        self.injector.eval()

        # Upper L18..L25 -> 4 KDAHybridLayer blocks
        self.kda_layers = [KDAHybridLayer(1024, 8, 128, 3072, 4).to(self.device, dtype=self.dtype) for _ in range(4)]
        kda_sd = torch.load(self.bundle_dir / "kda_l18_25_4blocks_polished.pt", map_location=self.device, weights_only=False)
        for i, kb in enumerate(self.kda_layers):
            kb.load_state_dict(kda_sd[f"kda_r{i}"])
            kb.eval()

        # 2L CodePredictor
        cp = self.talker.code_predictor
        cp_2l = copy.deepcopy(cp.model).to(self.device, dtype=self.dtype)
        cp_2l.layers = nn.ModuleList([copy.deepcopy(cp.model.layers[0]), copy.deepcopy(cp.model.layers[4])]).to(self.device, dtype=self.dtype)
        for idx_l, lyr in enumerate(cp_2l.layers):
            if hasattr(lyr, "self_attn") and hasattr(lyr.self_attn, "layer_idx"):
                lyr.self_attn.layer_idx = idx_l
        cp_sd = torch.load(self.bundle_dir / "code_predictor_2l.pt", map_location=self.device, weights_only=False)["cp_2l_state_dict"]
        cp_2l.load_state_dict(cp_sd)
        cp.model = cp_2l.eval()

        self._base_l11_27 = copy.deepcopy(self.talker.model.layers[11:28]).cpu()
        self._active_lang: LangCode | None = None
        self.set_language("ko")

        if compile_model and self.device.startswith("cuda"):
            torch._dynamo.config.cache_size_limit = 64
            cp.model = torch.compile(cp.model, mode="default", dynamic=True)
            for li in list(range(0, 18)) + [26, 27]:
                self.talker.model.layers[li] = torch.compile(self.talker.model.layers[li], mode="default", dynamic=True)

    def set_language(self, lang: LangCode) -> None:
        if lang == self._active_lang:
            return
        if lang not in LANG_MAP:
            raise ValueError(f"Unsupported language '{lang}'. Supported: ko, en, ja")
        for offset in range(17):
            self.talker.model.layers[11 + offset].load_state_dict(self._base_l11_27[offset].state_dict())
        p_orig = torch.load(self.bundle_dir / f"pack_{lang}.pt", map_location="cpu", weights_only=False)["lora_state_dict"]
        p_v2 = torch.load(self.bundle_dir / f"pack_{lang}_v2.pt", map_location="cpu", weights_only=False)["lora_state_dict"]
        _merge_pack(self.talker.model.layers, p_orig, p_v2, self.device, self.dtype)
        self._active_lang = lang

    @torch.inference_mode()
    def synthesize(
        self,
        text: str,
        *,
        svoice_path: str | Path,
        semo_path: str | Path,
        emotion: str = "neutral",
        lang: LangCode = "ko",
        intensity: float = 1.0,
        temperature: float = 0.85,
        top_p: float = 0.90,
        max_steps: int = 150,
    ) -> tuple[np.ndarray, int]:
        self.set_language(lang)
        spk_2048, _ = load_svoice(svoice_path, bridge=self.bridge)
        emo_bank, _ = load_semo(semo_path)
        if emotion not in emo_bank:
            raise KeyError(f"Emotion '{emotion}' not found in {semo_path}. Available: {sorted(emo_bank.keys())}")

        xv2048 = spk_2048.to(self.device, dtype=self.dtype).view(1, 2048)
        emo2048 = emo_bank[emotion].to(self.device, dtype=self.dtype)
        neu2048 = emo_bank["neutral"].to(self.device, dtype=self.dtype)

        spk1024 = self.voice_bridge(xv2048)
        spk1024 = spk1024 / (spk1024.norm() + 1e-8) * self.spk06_norm
        emo1024 = self.emo_bridge(emo2048)

        talker = self.talker
        tc = self.tc
        cp = talker.code_predictor
        eos_id = tc.codec_eos_token_id

        asst_ids = self.model.processor(text=self.model._build_assistant_text(text), return_tensors="pt")["input_ids"].to(self.device)
        tts_bos, tts_eos, tts_pad = talker.text_projection(
            talker.get_text_embeddings()(
                torch.tensor([[self.cfg.tts_bos_token_id, self.cfg.tts_eos_token_id, self.cfg.tts_pad_token_id]], device=self.device)
            )
        ).chunk(3, dim=1)
        lang_id = tc.codec_language_id[LANG_MAP[lang]]
        c0 = talker.get_input_embeddings()(
            torch.tensor([[tc.codec_think_id, tc.codec_think_bos_id, lang_id, tc.codec_think_eos_id]], device=self.device)
        )
        c1 = talker.get_input_embeddings()(torch.tensor([[tc.codec_pad_id, tc.codec_bos_id]], device=self.device))
        c_all = torch.cat([c0, spk1024.view(1, 1, -1), c1], dim=1)
        role_emb = talker.text_projection(talker.get_text_embeddings()(asst_ids[:, :3]))
        pre_emb = torch.cat([tts_pad.expand(-1, c_all.shape[1] - 2, -1), tts_bos], dim=1) + c_all[:, :-1]
        txt_body = torch.cat([talker.text_projection(talker.get_text_embeddings()(asst_ids[:, 3:-5])), tts_eos], dim=1)
        pad_c = talker.get_input_embeddings()(torch.full((1, txt_body.shape[1]), tc.codec_pad_id, device=self.device, dtype=torch.long))
        bos_step = tts_pad + talker.get_input_embeddings()(torch.tensor([[tc.codec_bos_id]], device=self.device))
        pref = torch.cat([emo1024, role_emb, pre_emb, txt_body + pad_c, bos_step], dim=1)
        P = pref.shape[1]

        u_e, u_s = self.injector.compute_cond(emo2048, neu2048, xv2048, intensity=intensity)
        pref_mask = torch.zeros((1, P, 1), device=self.device, dtype=torch.float32)
        pref_mask[0, P - 1, 0] = 1.0
        step_mask = torch.ones((1, 1, 1), device=self.device, dtype=torch.float32)

        for kb in self.kda_layers:
            kb.reset_cache()

        def step_fn(inputs_embeds, am, pkv, cache_pos):
            sl = inputs_embeds.shape[1]
            pos_ids = cache_pos.view(1, sl).expand(3, 1, sl)
            pos_emb = talker.model.rotary_emb(inputs_embeds, pos_ids)
            cm = torch.triu(torch.full((1, 1, sl, sl), float("-inf"), device=self.device, dtype=self.dtype), diagonal=1) if sl > 1 else None
            h = inputs_embeds
            for li in range(0, 6):
                h = talker.model.layers[li](h, attention_mask=cm, position_embeddings=pos_emb, past_key_values=pkv, cache_position=cache_pos, use_cache=True)[0]
            h = self.injector(h, u_e, u_s, am)
            for li in range(6, 18):
                h = talker.model.layers[li](h, attention_mask=cm, position_embeddings=pos_emb, past_key_values=pkv, cache_position=cache_pos, use_cache=True)[0]
            for kb in self.kda_layers:
                h = kb(h, attention_mask=cm, use_cache=True)
            for li in (26, 27):
                h = talker.model.layers[li](h, attention_mask=cm, position_embeddings=pos_emb, past_key_values=pkv, cache_position=cache_pos, use_cache=True)[0]
            return talker.model.norm(h), pkv

        pkv = DynamicCache()
        h_pref, pkv = step_fn(pref, pref_mask, pkv, torch.arange(P, device=self.device, dtype=torch.long))
        h = h_pref[:, -1, :]

        suppress_mask = torch.zeros(tc.vocab_size, device=self.device, dtype=torch.bool)
        for sid in range(tc.vocab_size - 1024, tc.vocab_size):
            if sid != eos_id:
                suppress_mask[sid] = True

        frames = []
        cur_pos = P
        for step in range(max_steps):
            logits = talker.codec_head(h).float()[0]
            logits[suppress_mask] = -1e9
            if step < 6:
                logits[eos_id] = -1e9
            logits = logits / temperature
            sl, si = torch.sort(logits, descending=True)
            probs = F.softmax(sl, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            rm = cum > top_p
            rm[1:] = rm[:-1].clone()
            rm[0] = False
            sl[rm] = -1e9
            c0_tok = int(si[torch.multinomial(F.softmax(sl, dim=-1), 1)].item())
            if c0_tok == eos_id:
                break

            c0_emb = talker.get_input_embeddings()(torch.tensor([[c0_tok]], device=self.device, dtype=torch.long))
            cp_in = torch.cat([h.unsqueeze(1), c0_emb], dim=1)
            proj_in = cp.small_to_mtp_projection(cp_in) if getattr(cp, "small_to_mtp_projection", None) is not None else cp_in
            cp_out = cp.model(inputs_embeds=proj_in, use_cache=True)
            cp_pkv, h_cp = cp_out.past_key_values, cp_out.last_hidden_state[:, -1, :]
            aud_emb = c0_emb.clone()
            sub_toks = [c0_tok]
            for g in range(1, 16):
                lg = cp.lm_head[g - 1](h_cp).float()[0] / 0.8
                tok_g = int(torch.multinomial(F.softmax(lg, dim=-1), 1).item())
                sub_toks.append(tok_g)
                emb_g = cp.get_input_embeddings()[g - 1](torch.tensor([[tok_g]], device=self.device, dtype=torch.long))
                aud_emb = aud_emb + emb_g
                if g < 15:
                    pe = cp.small_to_mtp_projection(emb_g) if getattr(cp, "small_to_mtp_projection", None) is not None else emb_g
                    cp_out = cp.model(inputs_embeds=pe, past_key_values=cp_pkv, use_cache=True)
                    cp_pkv, h_cp = cp_out.past_key_values, cp_out.last_hidden_state[:, -1, :]
            frames.append(sub_toks)
            h_step, pkv = step_fn(aud_emb + tts_pad, step_mask, pkv, torch.tensor([cur_pos], device=self.device, dtype=torch.long))
            h = h_step[:, -1, :]
            cur_pos += 1

        codes = torch.tensor(frames, device=self.device, dtype=torch.long)
        wavs, sr = self.model.model.speech_tokenizer.decode([{"audio_codes": codes}])
        return np.asarray(wavs[0], dtype=np.float32), int(sr)
