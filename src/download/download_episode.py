"""Download an After War Gundam X episode and its official Korean subtitles via yt-dlp."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_URL = "https://www.youtube.com/watch?v=TTnmp3_vAX4"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "Original"


def find_ffmpeg_dir() -> str | None:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return str(Path(ffmpeg_path).parent)
    winget_packages = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    if winget_packages.exists():
        matches = list(winget_packages.rglob("ffmpeg.exe"))
        if matches:
            return str(matches[0].parent)
    return None


def download_episode(url: str, output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_dir = find_ffmpeg_dir()

    base_cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist"]
    if ffmpeg_dir:
        base_cmd += ["--ffmpeg-location", ffmpeg_dir]

    # 1. Download best video + best audio merged to mp4
    video_cmd = base_cmd + [
        "-f",
        "bv*[ext=mp4]+ba[ext=m4a]/bv*+ba/b",
        "--merge-output-format",
        "mp4",
        "-o",
        str(output_dir / f"{prefix}.%(ext)s"),
        url,
    ]
    print(f"[download] Video command: {' '.join(video_cmd)}")
    subprocess.run(video_cmd, check=True)

    # 2. Download official manual Korean subtitles (srt)
    sub_cmd = base_cmd + [
        "--skip-download",
        "--write-subs",
        "--sub-langs",
        "ko",
        "--sub-format",
        "srt/vtt",
        "--convert-subs",
        "srt",
        "-o",
        str(output_dir / f"{prefix}.%(ext)s"),
        url,
    ]
    print(f"[download] Subtitle command: {' '.join(sub_cmd)}")
    subprocess.run(sub_cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help="YouTube episode URL")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save video and subtitles",
    )
    parser.add_argument(
        "--prefix",
        default="GundamX_EP01",
        help="Output filename prefix (without extension)",
    )
    args = parser.parse_args()
    download_episode(args.url, args.output_dir, args.prefix)


if __name__ == "__main__":
    main()
