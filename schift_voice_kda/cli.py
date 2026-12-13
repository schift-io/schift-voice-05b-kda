"""CLI for Schift-Voice-0.5B-KDA and Schift VoiceMarket (.svoice / .semo) packs."""
from __future__ import annotations

import argparse
import json
import soundfile as sf

from .pack_format import SchiftHubClient, verify_pack_integrity
from .runtime import SchiftVoiceKDA


def main():
    parser = argparse.ArgumentParser(prog="schift-voice-kda", description="Schift-Voice-0.5B-KDA 1-Pass KO/EN/JA TTS CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_syn = sub.add_parser("synth", help="Synthesize speech from text + .svoice + .semo")
    p_syn.add_argument("--bundle", required=True, help="Path to Schift-Voice-0.5B-KDA release bundle directory")
    p_syn.add_argument("--svoice", required=True, help="Path to .svoice voice pack")
    p_syn.add_argument("--semo", required=True, help="Path to .semo emotion pack")
    p_syn.add_argument("--text", required=True, help="Input text")
    p_syn.add_argument("--lang", default="ko", choices=["ko", "en", "ja"])
    p_syn.add_argument("--emotion", default="neutral")
    p_syn.add_argument("--intensity", type=float, default=1.0)
    p_syn.add_argument("--out", default="output.wav")
    p_syn.add_argument("--compile", action="store_true", help="Enable torch.compile acceleration on CUDA")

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
    if args.cmd == "synth":
        engine = SchiftVoiceKDA(args.bundle, compile_model=args.compile)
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
