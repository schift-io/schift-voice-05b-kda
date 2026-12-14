# Schift VoiceMarket Pack Format Specification (v1 / v2)

Schift VoiceMarket Hub manages portable voice identity (`.svoice`) and emotion/prosody (`.semo`) embeddings as **pickle-free, SHA-256 verified JSON files**.

## 1. Security & Safety Guarantees
- **Zero Pickle**: No `torch.load` / `pickle` deserialization on user-shared packs. Every pack is pure UTF-8 JSON with base64-encoded `float16` raw tensor bytes.
- **Per-Tensor SHA-256**: Every tensor block carries an explicit SHA-256 digest checked before conversion to `torch.Tensor`.
- **Decoupled Ownership**: Voice identity (`.svoice`, ~5.8 KB in v1 / ~12.9 KB in v2) and emotion style (`.semo`, ~3.0 MB) are stored, licensed, and versioned independently on Schift VoiceMarket Hub.

## 2. `.svoice` Schema

### 2.1 `schift.svoice.v1` (24 kHz `schift-voice-0.5b-kda`)

```json
{
  "schema": "schift.svoice.v1",
  "pack_id": "creator/voice-name",
  "name": "voice-name",
  "author": "creator",
  "license": "CC-BY-4.0",
  "languages": ["ko", "en", "ja"],
  "description": "Licensed speaker timbre embedding.",
  "backbone": "schift-voice-0.5b-kda",
  "x_vector": {
    "dtype": "float16",
    "shape": [2048],
    "sha256": "<64-hex-sha256>",
    "data_b64": "<base64-float16-bytes>"
  }
}
```

### 2.2 `schift.svoice.v2` (48 kHz `voxcpm2-48k-disentangled`)

Stores 3 seconds of continuous 25 Hz `AudioVAE V2` latents (`[64, T]`, `1 <= T <= 500`, `~12.9 KB` JSON) with zero raw WAV audio, enabling cross-lingual (`KO / EN / JA / ZH`) speaker lock across frozen `openbmb/VoxCPM2` + `DisentangledEmoInjector`.

```json
{
  "schema": "schift.svoice.v2",
  "pack_id": "creator/voice-name",
  "name": "voice-name",
  "author": "creator",
  "license": "Apache-2.0",
  "languages": ["ko", "en", "ja", "zh"],
  "description": "48kHz AudioVAE V2 speaker latents (zero raw WAV).",
  "backbone": "voxcpm2-48k-disentangled",
  "vae2_latents": {
    "dtype": "float16",
    "shape": [64, 75],
    "sha256": "<64-hex-sha256>",
    "data_b64": "<base64-float16-bytes>"
  }
}
```

## 3. `.semo` Schema (`schift.semo.v1`)

Every `.semo` pack MUST include a `"neutral"` baseline tensor so the `TokenGatedResidualInjector` computes exact zero-centered emotion deltas (`mean(U_e) - mean(U_n)`).

```json
{
  "schema": "schift.semo.v1",
  "pack_id": "schift/standard-17",
  "name": "standard-17",
  "author": "schift",
  "license": "Apache-2.0",
  "backbone": "schift-voice-0.5b-kda",
  "tags": ["angry", "calm", "excited", "laughs", "neutral", "sad", "whispers"],
  "embeddings": {
    "neutral": {
      "dtype": "float16",
      "shape": [1, 28, 2048],
      "sha256": "<64-hex-sha256>",
      "data_b64": "<base64-float16-bytes>"
    }
  }
}
```
