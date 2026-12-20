"""Synthesize Korean dubbed lines via a running GPT-SoVITS api_v2.py server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


def run_gptsovits(
    lines_json: Path,
    refs_dir: Path,
    out_dir: Path,
    api_url: str = "http://127.0.0.1:9880/tts",
    offset_sec: float = 0.0,
    clip_duration: float | None = None,
    overwrite: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = json.loads(lines_json.read_text(encoding="utf-8"))
    end_bound = (offset_sec + clip_duration) if clip_duration is not None else float("inf")

    generated = 0
    for entry in lines:
        if entry.get("keep_original"):
            continue
        if entry["end"] <= offset_sec or entry["start"] >= end_bound:
            continue

        idx = entry["index"]
        ref_wav = refs_dir / f"line_{idx:04d}.wav"
        out_wav = out_dir / f"line_{idx:04d}.wav"
        if not ref_wav.exists():
            continue
        if out_wav.exists() and not overwrite:
            continue

        text = entry["text"].strip()
        if not text:
            continue

        payload = {
            "text": text,
            "text_lang": "ko",
            "ref_audio_path": str(ref_wav.resolve()),
            "prompt_text": "",
            "prompt_lang": "ja",
            "text_split_method": "cut5",
            "batch_size": 1,
            "speed_factor": 1.0,
            "media_type": "wav",
        }
        print(f"[gptsovits] Line {idx:04d}: {text}")
        resp = requests.post(api_url, json=payload, timeout=180)
        resp.raise_for_status()
        out_wav.write_bytes(resp.content)
        generated += 1

    print(f"[gptsovits] Done! Generated {generated} clips -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--refs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--api-url", default="http://127.0.0.1:9880/tts")
    parser.add_argument("--offset-sec", type=float, default=0.0)
    parser.add_argument("--clip-duration", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_gptsovits(
        lines_json=args.lines,
        refs_dir=args.refs_dir,
        out_dir=args.out_dir,
        api_url=args.api_url,
        offset_sec=args.offset_sec,
        clip_duration=args.clip_duration,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
