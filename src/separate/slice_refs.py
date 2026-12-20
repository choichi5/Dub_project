"""Slice isolated Japanese vocal track into per-line reference WAVs for zero-shot voice cloning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def slice_references(
    vocals_wav: Path,
    lines_json: Path,
    out_dir: Path,
    offset_sec: float = 0.0,
    clip_duration: float | None = None,
    pad_sec: float = 0.08,
    min_dur: float = 0.4,
    max_dur: float = 15.0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    audio, sr = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    total_sec = len(mono) / sr
    end_bound = (offset_sec + clip_duration) if clip_duration else (offset_sec + total_sec)

    lines = json.loads(lines_json.read_text(encoding="utf-8"))
    saved = 0
    for entry in lines:
        if entry.get("keep_original"):
            continue
        start = entry["start"]
        end = entry["end"]
        if end <= offset_sec or start >= end_bound:
            continue

        s_sec = max(0.0, start - offset_sec - pad_sec)
        e_sec = min(total_sec, end - offset_sec + pad_sec)
        if e_sec - s_sec < min_dur:
            e_sec = min(total_sec, s_sec + min_dur)
        if e_sec - s_sec > max_dur:
            e_sec = s_sec + max_dur

        s_idx = int(s_sec * sr)
        e_idx = int(e_sec * sr)
        seg = mono[s_idx:e_idx]
        if len(seg) == 0:
            continue

        # Light peak normalization so TTS reference encoder sees consistent volume
        peak = float(np.max(np.abs(seg)))
        if peak > 1e-4:
            seg = seg * (0.9 / peak)

        out_path = out_dir / f"line_{entry['index']:04d}.wav"
        sf.write(str(out_path), seg, sr)
        saved += 1

    print(f"[slice_refs] Saved {saved} reference clips -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocals", type=Path, required=True)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--offset-sec", type=float, default=0.0)
    parser.add_argument("--clip-duration", type=float, default=None)
    args = parser.parse_args()
    slice_references(
        vocals_wav=args.vocals,
        lines_json=args.lines,
        out_dir=args.out_dir,
        offset_sec=args.offset_sec,
        clip_duration=args.clip_duration,
    )


if __name__ == "__main__":
    main()
