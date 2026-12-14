"""CLI for Schift-Voice-0.5B-KDA and Schift VoiceMarket (.svoice / .semo) packs."""
from __future__ import annotations

import argparse
import json
import soundfile as sf

from .pack_format import SchiftHubClient, convert_svoice, load_svoice_bridge, verify_pack_integrity
from .runtime import SchiftVoiceKDA
from .voxcpm2_runtime import SchiftVoiceVoxCPM2


def main():
    parser = argparse.ArgumentParser(prog="schift-voice-kda", description="Schift Voice Runtime (0.5B-KDA & 48kHz VoxCPM2) CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_syn = sub.add_parser("synth", help="Synthesize speech from text + .svoice + .semo")
    p_syn.add_argument("--engine", default="kda", choices=["kda", "voxcpm2"], help="TTS backend engine (kda=24kHz 0.5B, voxcpm2=48kHz)")
    p_syn.add_argument("--bundle", help="Path to Schift-Voice-0.5B-KDA release bundle directory (for --engine kda)")
    p_syn.add_argument("--voxcpm2-dir", help="Path or HF repo for openbmb/VoxCPM2 (for --engine voxcpm2)")
    p_syn.add_argument("--emo-ckpt", help="Path to disentangled_emo_best.pt (for --engine voxcpm2)")
    p_syn.add_argument("--bridge", help="Optional path to svoice_v1_v2_bridge.pt for v1<->v2 pack compatibility")
    p_syn.add_argument("--svoice", required=True, help="Path to .svoice voice pack (v1 or v2)")
    p_syn.add_argument("--semo", required=True, help="Path to .semo emotion pack")
    p_syn.add_argument("--text", required=True, help="Input text")
    p_syn.add_argument("--lang", default="ko", choices=["ko", "en", "ja", "zh"])
    p_syn.add_argument("--emotion", default="neutral")
    p_syn.add_argument("--intensity", type=float, default=1.0)
    p_syn.add_argument("--out", default="output.wav")
    p_syn.add_argument("--compile", action="store_true", help="Enable torch.compile acceleration on CUDA")

    p_sv2 = sub.add_parser("create-svoice-v2", help="Encode a 3s WAV reference into a pickle-free .svoice v2 pack")
    p_sv2.add_argument("--voxcpm2-dir", required=True, help="Path or HF repo for openbmb/VoxCPM2")
    p_sv2.add_argument("--wav", required=True, help="Input reference WAV file")
    p_sv2.add_argument("--out", required=True, help="Output .svoice file path")
    p_sv2.add_argument("--name", required=True, help="Voice display name")
    p_sv2.add_argument("--max-sec", type=float, default=3.0, help="Max reference duration in seconds")
    p_sv2.add_argument("--bridge", help="Optional path to svoice_v1_v2_bridge.pt to embed v1-compatible x_vector")

    p_conv = sub.add_parser("convert-svoice", help="Convert .svoice between v1 and v2 using SVoiceCrossBridge")
    p_conv.add_argument("--in", dest="in_path", required=True, help="Input .svoice file (v1 or v2)")
    p_conv.add_argument("--out", required=True, help="Output .svoice file path")
    p_conv.add_argument("--to", choices=["v1", "v2"], default="v2", help="Target schema version")
    p_conv.add_argument("--bridge", help="Path to svoice_v1_v2_bridge.pt")

    p_ver = sub.add_parser("verify-pack", help="Verify SHA-256 integrity of a .svoice or .semo pack")
    p_ver.add_argument("path", help="Path to .svoice or .semo file")

    p_pull = sub.add_parser("pull", help="Pull a verified .svoice or .semo pack from Schift VoiceMarket Hub")
    p_pull.add_argument("pack_ref", help="Pack reference (e.g. schift/standard-17)")
    p_pull.add_argument("--kind", choices=["svoice", "semo"], default="svoice")

    args = parser.parse_args()
    if args.cmd == "verify-pack":
        print(json.dumps(verify_pack_integrity(args.path), ensure_ascii=False, indent=2))
        return
    if args.cmd == "pull":
        local_p = SchiftHubClient().pull(args.pack_ref, kind=args.kind)
        print(f"Pulled and verified: {local_p}")
        return
    if args.cmd == "create-svoice-v2":
        engine = SchiftVoiceVoxCPM2(args.voxcpm2_dir, bridge_ckpt=args.bridge)
        out_p = engine.create_svoice_v2(args.wav, args.out, name=args.name, max_sec=args.max_sec)
        print(f"Saved .svoice v2: {out_p} ({out_p.stat().st_size} bytes)")
        return
    if args.cmd == "convert-svoice":
        bridge = load_svoice_bridge(args.bridge) if args.bridge else None
        out_p = convert_svoice(args.in_path, args.out, target_version=args.to, bridge=bridge)
        print(f"Converted to {args.to}: {out_p} ({out_p.stat().st_size} bytes)")
        return
    if args.cmd == "synth":
        if args.engine == "voxcpm2":
            if not args.voxcpm2_dir or not args.emo_ckpt:
                parser.error("--voxcpm2-dir and --emo-ckpt are required when --engine voxcpm2")
            engine = SchiftVoiceVoxCPM2(args.voxcpm2_dir, args.emo_ckpt, args.semo, bridge_ckpt=args.bridge)
            wav, sr = engine.synthesize(
                args.text,
                svoice_path=args.svoice,
                emotion=args.emotion,
                intensity=args.intensity,
            )
        else:
            if not args.bundle:
                parser.error("--bundle is required when --engine kda")
            engine = SchiftVoiceKDA(args.bundle, compile_model=args.compile, bridge_ckpt=args.bridge)
            wav, sr = engine.synthesize(
                args.text,
                svoice_path=args.svoice,
                semo_path=args.semo,
                emotion=args.emotion,
                lang=args.lang,
                intensity=args.intensity,
            )
        sf.write(args.out, wav, sr, subtype="PCM_16")
        print(f"Saved {args.out} ({len(wav) / sr:.2f}s @ {sr} Hz)")


if __name__ == "__main__":
    main()
