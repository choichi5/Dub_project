"""Extract audio from video and separate vocals from BGM+SFX using Demucs."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def find_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path
    winget_packages = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    if winget_packages.exists():
        matches = list(winget_packages.rglob("ffmpeg.exe"))
        if matches:
            return str(matches[0])
    raise FileNotFoundError("ffmpeg.exe not found on PATH or WinGet packages")


def extract_wav(video_path: Path, out_wav: Path, start: float | None = None, duration: float | None = None) -> None:
    ffmpeg = find_ffmpeg()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(video_path)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(out_wav)]
    print(f"[separate] Extracting audio -> {out_wav}")
    subprocess.run(cmd, check=True)


def run_demucs(audio_wav: Path, out_dir: Path, model: str = "htdemucs") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "demucs.separate",
        "--two-stems",
        "vocals",
        "-n",
        model,
        "-o",
        str(out_dir),
        str(audio_wav),
    ]
    print(f"[separate] Running Demucs ({model})...")
    subprocess.run(cmd, check=True)

    stem_dir = out_dir / model / audio_wav.stem
    vocals = stem_dir / "vocals.wav"
    no_vocals = stem_dir / "no_vocals.wav"
    if not vocals.exists() or not no_vocals.exists():
        raise FileNotFoundError(f"Expected Demucs outputs not found in {stem_dir}")
    return vocals, no_vocals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "Original/EP01/video/GundamX_EP01.mp4",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "Original/EP01/work",
    )
    parser.add_argument("--model", default="htdemucs")
    parser.add_argument("--start", type=float, default=None, help="Optional clip start (seconds)")
    parser.add_argument("--duration", type=float, default=None, help="Optional clip duration (seconds)")
    parser.add_argument("--tag", default="full", help="Output subfolder tag (e.g. full or sample)")
    args = parser.parse_args()

    out_dir = args.work_dir / args.tag
    raw_wav = out_dir / "original_audio.wav"
    extract_wav(args.video, raw_wav, start=args.start, duration=args.duration)
    vocals, no_vocals = run_demucs(raw_wav, out_dir / "demucs", model=args.model)
    print(f"[separate] Done!\n  vocals:    {vocals}\n  no_vocals: {no_vocals}")


if __name__ == "__main__":
    main()
