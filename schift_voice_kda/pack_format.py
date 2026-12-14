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

SVOICE_SCHEMA = "schift.svoice.v1"
SVOICE_V2_SCHEMA = "schift.svoice.v2"
SEMO_SCHEMA = "schift.semo.v1"
DEFAULT_HUB_URL = os.environ.get("SCHIFT_VOICEMARKET_HUB", "https://hub.schift.io/voicemarket/v1")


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


def load_svoice(path: str | Path) -> tuple[torch.Tensor, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SVOICE_SCHEMA:
        raise ValueError(f"Invalid .svoice schema: {data.get('schema')}")
    vec = _decode_tensor(data["x_vector"])
    meta = {k: v for k, v in data.items() if k != "x_vector"}
    return vec, meta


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
    """Save pickle-free Canonical .svoice v2 (~12.9 KB JSON, AudioVAE V2 3s latents, zero raw WAV)."""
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


def load_svoice_v2(path: str | Path) -> tuple[torch.Tensor, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SVOICE_V2_SCHEMA:
        raise ValueError(f"Invalid .svoice v2 schema: {data.get('schema')}")
    lat = _decode_tensor(data["vae2_latents"])
    if lat.ndim != 2 or lat.shape[0] != 64:
        raise ValueError(f"Expected vae2_latents shape [64, T], got {list(lat.shape)}")
    if "x_vector" in data:
        xv = _decode_tensor(data["x_vector"])
        if xv.ndim != 1 or xv.shape[0] != 2048:
            raise ValueError(f"Expected optional x_vector shape [2048], got {list(xv.shape)}")
    meta = {k: v for k, v in data.items() if k not in ("vae2_latents", "x_vector")}
    return lat, meta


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
