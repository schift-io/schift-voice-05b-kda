---
license: apache-2.0
language:
- ko
- en
- ja
base_model: Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
pipeline_tag: text-to-speech
tags:
- tts
- text-to-speech
- expressive-tts
- kimi-delta-attention
- kda
- schift-voicemarket
- svoice
- semo
---

# Schift-Voice-0.5B-KDA

**0.495B Active KO / EN / JA 1-Pass Expressive TTS Runtime** — Apache 2.0

Schift-Voice-0.5B-KDA is an open-weight multilingual (Korean, English, Japanese) expressive speech synthesis runtime derived from `Qwen3-TTS-12Hz-0.6B-CustomVoice`. It separates **Voice Identity (`.svoice`)** and **Emotion/Prosody (`.semo`)** into safe, pickle-free portable packs managed through **Schift VoiceMarket Hub**.

- **Code Repository**: [github.com/schift-io/schift-voice-05b-kda](https://github.com/schift-io/schift-voice-05b-kda)
- **Weights**: [huggingface.co/schift-io/schift-voice-0.5b-kda](https://huggingface.co/schift-io/schift-voice-0.5b-kda)

## Architecture

```text
Inputs: (Text, Lang in {ko, en, ja}, .svoice, .semo)
  -> L00..L05 Softmax (Shared Multilingual Core + Universal Speaker Hub)
  -> FP32 Token-Gated Residual Injector (L05 boundary, audio positions only)
  -> L06..L10 Softmax (Shared Multilingual Trunk)
  -> L11..L17 Softmax (Pluggable Language Pack: ko / en / ja, 11.8 MB each)
  -> L18..L25 4x KDAHybridLayer (Kimi Delta Attention, O(1) state, -62.9M)
  -> L26..L27 Softmax (Codec Readout)
  -> 2L CodePredictor (c1..c15, -47.2M, 2.5x faster sub-codec)
  -> 12 Hz Speech Tokenizer -> 24 kHz WAV / FLAC
```

## Key Benchmarks (RTX 4090, 1-Pass Zero-CFG Inference)

| Metric | 28L + 5L CP Baseline | **Schift-Voice-0.5B-KDA (24L KDA + 2L CP)** |
|---|---:|---:|
| Active Talker Compute (excl. text LUT) | `605.1M` | **`495.1M` (`0.495B`, `-110.0M`)** |
| Eager PyTorch Speed | `RTF 1.76` | **`RTF 0.98`** (`1.02x` realtime) |
| `torch.compile` Speed | — | **`RTF 0.599`** (`1.67x` realtime, `2.94x` vs baseline) |
| KO Held-Out Neutral CER (12 clips) | `2.77%` | **`2.78%`** (`9/12` `0.0%`, `DynRange 7.4 dB`) |
| EN Held-Out Neutral WER (6 clips) | `0.00%` | **`0.00%`** (`6/6`, `DynRange 5.5 dB`) |
| JA Held-Out Neutral CER (6 clips) | `0.00%` | **`0.00%`** (`6/6`, `DynRange 3.8 dB`) |

## Quickstart

```bash
pip install -e ".[cuda]"

# Verify .svoice / .semo SHA-256 integrity
schift-voice-kda verify-pack path/to/voice.svoice

# Pull official packs from Schift VoiceMarket Hub
schift-voice-kda pull schift/standard-17 --kind semo

# Synthesize 1-Pass expressive audio
schift-voice-kda synth \
  --bundle /path/to/schift_voice_05b_kda_release \
  --svoice voice.svoice \
  --semo standard_17.semo \
  --lang ko \
  --emotion excited \
  --text "내일 아침 아홉 시에 역 앞에서 만나자." \
  --compile \
  --out output.wav
```

## Schift VoiceMarket Hub (`.svoice` & `.semo`)

This repository ships the open-weight runtime and format specification. Licensed voice packs (`.svoice`, ~5.8 KB) and emotion packs (`.semo`, ~3.0 MB) are distributed and verified via **Schift VoiceMarket Hub**. See [VOICEMARKET_FORMAT.md](VOICEMARKET_FORMAT.md) for the pickle-free JSON + SHA-256 specification.

## License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
