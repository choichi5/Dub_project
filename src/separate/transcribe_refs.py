"""Transcribe isolated Japanese reference clips with Whisper for CosyVoice 3 zero-shot / GPT-SoVITS."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf


def ensure_ffmpeg_in_path() -> None:
    if shutil.which("ffmpeg"):
        return
    winget_packages = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    if winget_packages.exists():
        matches = list(winget_packages.rglob("ffmpeg.exe"))
        if matches:
            os.environ["PATH"] = str(matches[0].parent) + os.pathsep + os.environ.get("PATH", "")


def load_audio_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        new_len = int(round(len(mono) * 16000 / sr))
        mono = np.interp(
            np.linspace(0, len(mono) - 1, new_len),
            np.linspace(0, len(mono) - 1, len(mono)),
            mono,
        ).astype(np.float32)
    return mono


def transcribe_refs(refs_dir: Path, out_json: Path, model_name: str = "small", language: str = "ja") -> None:
    ensure_ffmpeg_in_path()
    import whisper

    print(f"[transcribe] Loading Whisper '{model_name}' on CUDA...")
    model = whisper.load_model(model_name, device="cuda")

    results: dict[str, str] = {}
    for wav_path in sorted(refs_dir.glob("*.wav")):
        audio = load_audio_16k(wav_path)
        res = model.transcribe(audio, language=language, fp16=True, without_timestamps=True)
        text = (res.get("text") or "").strip()
        results[wav_path.stem] = text
        print(f"[transcribe] {wav_path.stem}: {text}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[transcribe] Saved {len(results)} transcripts -> {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="ja")
    args = parser.parse_args()
    transcribe_refs(args.refs_dir, args.out, model_name=args.model, language=args.language)


if __name__ == "__main__":
    main()
