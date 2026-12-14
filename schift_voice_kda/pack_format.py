"""Schift VoiceMarket Open Pack Format (.svoice / .semo) & Hub Client.

Pickle-free JSON + base64 float16 tensor encoding + SHA-256 payload integrity.
All official voice (.svoice) and emotion (.semo) packs are managed via Schift VoiceMarket Hub.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SVOICE_SCHEMA = "schift.svoice.v1"
SVOICE_V2_SCHEMA = "schift.svoice.v2"
SEMO_SCHEMA = "schift.semo.v1"
DEFAULT_HUB_URL = os.environ.get("SCHIFT_VOICEMARKET_HUB", "https://hub.schift.io/voicemarket/v1")


class SVoiceCrossBridge(nn.Module):
    """Bidirectional adapter between schift.svoice.v1 (2048d x_vector) and schift.svoice.v2 ([64, 75] AudioVAE V2)."""

    def __init__(self, target_frames: int = 75):
        super().__init__()
        self.target_frames = target_frames
        self.v2_to_v1_net = nn.Sequential(
            nn.LayerNorm(64 * 4),
            nn.Linear(64 * 4, 1024),
            nn.SiLU(),
            nn.Linear(1024, 1024),
            nn.SiLU(),
            nn.Linear(1024, 2048),
        )
        self.v1_to_v2_net = nn.Sequential(
            nn.LayerNorm(2048),
            nn.Linear(2048, 1024),
            nn.SiLU(),
            nn.Linear(1024, 1024),
            nn.SiLU(),
            nn.Linear(1024, 64 * target_frames),
        )

    @torch.inference_mode()
    def v2_to_v1(self, z: torch.Tensor) -> torch.Tensor:
        squeeze = z.ndim == 2
        if squeeze:
            z = z.unsqueeze(0)
        dev = next(self.v2_to_v1_net.parameters()).device
        zf = z.to(dev, dtype=torch.float32)
        stats = torch.cat(
            [zf.mean(dim=-1), zf.std(dim=-1, unbiased=False), zf.amin(dim=-1), zf.amax(dim=-1)],
            dim=-1,
        )
        out = self.v2_to_v1_net(stats).cpu()
        return out.squeeze(0) if squeeze else out

    @torch.inference_mode()
    def v1_to_v2(self, x_vector: torch.Tensor) -> torch.Tensor:
        squeeze = x_vector.ndim == 1
        if squeeze:
            x_vector = x_vector.unsqueeze(0)
        dev = next(self.v1_to_v2_net.parameters()).device
        out = self.v1_to_v2_net(x_vector.to(dev, dtype=torch.float32)).view(-1, 64, self.target_frames).cpu()
        return out.squeeze(0) if squeeze else out


def load_svoice_bridge(ckpt_path: str | Path, device: str = "cpu") -> SVoiceCrossBridge:
    sd = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    bridge = SVoiceCrossBridge(target_frames=int(sd.get("target_frames", 75))).to(device)
    bridge.load_state_dict({k: v.float() for k, v in sd["bridge"].items()}, strict=True)
    return bridge.eval()


def _encode_tensor(t: torch.Tensor) -> dict[str, Any]:
    arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
    raw = arr.tobytes()
    return {
        "dtype": "float16",
        "shape": list(arr.shape),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "data_b64": base64.b64encode(raw).decode("ascii"),
    }


def _decode_tensor(obj: dict[str, Any]) -> torch.Tensor:
    if obj.get("dtype") != "float16":
        raise ValueError(f"Unsupported tensor dtype: {obj.get('dtype')}")
    raw = base64.b64decode(obj["data_b64"].encode("ascii"))
    digest = hashlib.sha256(raw).hexdigest()
    if digest != obj.get("sha256"):
        raise ValueError("SHA-256 mismatch: pack tensor integrity check failed")
    arr = np.frombuffer(raw, dtype=np.float16).reshape(tuple(obj["shape"])).copy()
    return torch.from_numpy(arr)


def save_svoice(
    path: str | Path,
    x_vector: torch.Tensor,
    *,
    name: str,
    pack_id: str = "",
    author: str = "schift",
    license_name: str = "Apache-2.0",
    languages: list[str] | None = None,
    description: str = "",
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SVOICE_SCHEMA,
        "pack_id": pack_id or f"{author}/{name}",
        "name": name,
        "author": author,
        "license": license_name,
        "languages": languages or ["ko", "en", "ja"],
        "description": description,
        "backbone": "schift-voice-0.5b-kda",
        "x_vector": _encode_tensor(x_vector.view(-1)),
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_svoice(
    path: str | Path,
    *,
    bridge: SVoiceCrossBridge | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load a 2048d x_vector from EITHER schift.svoice.v1 OR schift.svoice.v2."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = data.get("schema")
    if schema == SVOICE_SCHEMA:
        vec = _decode_tensor(data["x_vector"])
        meta = {k: v for k, v in data.items() if k != "x_vector"}
        return vec, meta
    if schema == SVOICE_V2_SCHEMA:
        meta = {k: v for k, v in data.items() if k not in ("vae2_latents", "x_vector")}
        if "x_vector" in data:
            vec = _decode_tensor(data["x_vector"])
            return vec, meta
        if bridge is not None:
            lat = _decode_tensor(data["vae2_latents"])
            return bridge.v2_to_v1(lat).to(torch.float16), meta
        raise ValueError(
            "schift.svoice.v2 pack has no embedded x_vector; pass bridge=load_svoice_bridge(...) for v2->v1 conversion"
        )
    raise ValueError(f"Invalid .svoice schema: {schema}")


def save_svoice_v2(
    path: str | Path,
    vae2_latents: torch.Tensor,
    *,
    name: str,
    pack_id: str = "",
    author: str = "schift",
    license_name: str = "Apache-2.0",
    languages: list[str] | None = None,
    x_vector: torch.Tensor | None = None,
    description: str = "",
) -> Path:
    """Save pickle-free Canonical .svoice v2 (~12.9 KB JSON, or ~18 KB dual v1+v2 when x_vector is embedded)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": SVOICE_V2_SCHEMA,
        "pack_id": pack_id or f"{author}/{name}",
        "name": name,
        "author": author,
        "license": license_name,
        "languages": languages or ["ko", "en", "ja", "zh"],
        "description": description,
        "backbone": "voxcpm2-48k-disentangled",
        "vae2_latents": _encode_tensor(vae2_latents),
    }
    if x_vector is not None:
        payload["x_vector"] = _encode_tensor(x_vector.view(-1))
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_svoice_v2(
    path: str | Path,
    *,
    bridge: SVoiceCrossBridge | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load [64, T] AudioVAE V2 latents from EITHER schift.svoice.v2 OR legacy schift.svoice.v1 (via bridge)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = data.get("schema")
    if schema == SVOICE_V2_SCHEMA:
        lat = _decode_tensor(data["vae2_latents"])
        if lat.ndim != 2 or lat.shape[0] != 64:
            raise ValueError(f"Expected vae2_latents shape [64, T], got {list(lat.shape)}")
        if "x_vector" in data:
            xv = _decode_tensor(data["x_vector"])
            if xv.ndim != 1 or xv.shape[0] != 2048:
                raise ValueError(f"Expected optional x_vector shape [2048], got {list(xv.shape)}")
        meta = {k: v for k, v in data.items() if k not in ("vae2_latents", "x_vector")}
        return lat, meta
    if schema == SVOICE_SCHEMA:
        if bridge is None:
            raise ValueError(
                "schift.svoice.v1 pack has no vae2_latents; pass bridge=load_svoice_bridge(...) for v1->v2 conversion"
            )
        xv = _decode_tensor(data["x_vector"])
        lat = bridge.v1_to_v2(xv).to(torch.float16)
        meta = {k: v for k, v in data.items() if k != "x_vector"}
        return lat, meta
    raise ValueError(f"Invalid .svoice schema: {schema}")


def convert_svoice(
    in_path: str | Path,
    out_path: str | Path,
    *,
    target_version: str = "v2",
    bridge: SVoiceCrossBridge | None = None,
) -> Path:
    """Convert .svoice between v1 and v2 (v2 output preserves both vae2_latents and x_vector for dual compatibility)."""
    data = json.loads(Path(in_path).read_text(encoding="utf-8"))
    name = str(data.get("name") or Path(in_path).stem)
    pack_id = str(data.get("pack_id") or "")
    author = str(data.get("author") or "schift")
    license_name = str(data.get("license") or "Apache-2.0")
    languages = data.get("languages") or ["ko", "en", "ja", "zh"]
    description = str(data.get("description") or "")

    if target_version == "v1":
        xv, _ = load_svoice(in_path, bridge=bridge)
        return save_svoice(
            out_path,
            xv,
            name=name,
            pack_id=pack_id,
            author=author,
            license_name=license_name,
            languages=languages,
            description=description,
        )
    if target_version == "v2":
        lat, _ = load_svoice_v2(in_path, bridge=bridge)
        xv = _decode_tensor(data["x_vector"]) if "x_vector" in data else (bridge.v2_to_v1(lat) if bridge is not None else None)
        return save_svoice_v2(
            out_path,
            lat,
            name=name,
            pack_id=pack_id,
            author=author,
            license_name=license_name,
            languages=languages,
            x_vector=xv,
            description=description,
        )
    raise ValueError(f"target_version must be 'v1' or 'v2', got {target_version!r}")


def save_semo(
    path: str | Path,
    embeddings: dict[str, torch.Tensor],
    *,
    name: str,
    pack_id: str = "",
    author: str = "schift",
    license_name: str = "Apache-2.0",
    description: str = "",
) -> Path:
    if "neutral" not in embeddings:
        raise ValueError(".semo pack must include a 'neutral' baseline embedding")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SEMO_SCHEMA,
        "pack_id": pack_id or f"{author}/{name}",
        "name": name,
        "author": author,
        "license": license_name,
        "description": description,
        "backbone": "schift-voice-0.5b-kda",
        "tags": sorted(embeddings.keys()),
        "embeddings": {k: _encode_tensor(v) for k, v in sorted(embeddings.items())},
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_semo(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SEMO_SCHEMA:
        raise ValueError(f"Invalid .semo schema: {data.get('schema')}")
    embs = {k: _decode_tensor(v) for k, v in data["embeddings"].items()}
    meta = {k: v for k, v in data.items() if k != "embeddings"}
    return embs, meta


def verify_pack_integrity(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    schema = data.get("schema")
    if schema == SVOICE_SCHEMA:
        vec, meta = load_svoice(p)
        return {"ok": True, "schema": schema, "shape": list(vec.shape), "meta": meta}
    if schema == SVOICE_V2_SCHEMA:
        lat, meta = load_svoice_v2(p)
        return {"ok": True, "schema": schema, "shape": list(lat.shape), "meta": meta}
    if schema == SEMO_SCHEMA:
        embs, meta = load_semo(p)
        return {"ok": True, "schema": schema, "num_tags": len(embs), "meta": meta}
    raise ValueError(f"Unknown Schift VoiceMarket schema: {schema}")


class SchiftHubClient:
    """Client for resolving .svoice and .semo packs from Schift VoiceMarket Hub."""

    def __init__(self, hub_url: str = DEFAULT_HUB_URL, cache_dir: str | Path | None = None):
        self.hub_url = hub_url.rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "schift-voicemarket"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def pull(self, pack_ref: str, kind: str = "svoice", token: str | None = None) -> Path:
        """Download and SHA-256 verify a pack (e.g. 'schift/standard-17' or 'creator/voice-a')."""
        if kind not in ("svoice", "semo"):
            raise ValueError("kind must be 'svoice' or 'semo'")
        safe_name = pack_ref.strip("/").replace("/", "__") + f".{kind}"
        local_path = self.cache_dir / safe_name
        url = f"{self.hub_url}/packs/{pack_ref.strip('/')}.{kind}"
        req = urllib.request.Request(url, headers={"User-Agent": "schift-voice-kda/0.1.0"})
        auth = token or os.environ.get("SCHIFT_HUB_TOKEN")
        if auth:
            req.add_header("Authorization", f"Bearer {auth}")
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        tmp = local_path.with_suffix(local_path.suffix + ".tmp")
        tmp.write_bytes(raw)
        verify_pack_integrity(tmp)
        tmp.replace(local_path)
        return local_path
