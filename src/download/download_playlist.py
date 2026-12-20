"""Download all episodes (video + official Korean SRT subtitles) organized by episode and file type."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLJV1h9xQ7Hx_RmW7By87bGVXlUSSd3Kgo"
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


def download_playlist(
    playlist_url: str,
    output_dir: Path,
    prefix: str,
    start_ep: int = 2,
    end_ep: int = 39,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_dir = find_ffmpeg_dir()
    archive_file = output_dir / "downloaded.txt"

    base_cmd = [sys.executable, "-m", "yt_dlp"]
    if ffmpeg_dir:
        base_cmd += ["--ffmpeg-location", ffmpeg_dir]

    list_cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--flat-playlist",
        "--playlist-items",
        f"{start_ep}-{end_ep}",
        "--print",
        "%(playlist_index)02d\t%(id)s\t%(title)s",
        playlist_url,
    ]
    res = subprocess.run(list_cmd, capture_output=True, text=True, check=True)
    episodes = [ln.strip().split("\t", 2) for ln in res.stdout.splitlines() if ln.strip()]
    print(f"[playlist] Found {len(episodes)} episodes to process ({start_ep:02d}-{end_ep:02d}).")

    for idx_str, vid_id, title in episodes:
        ep_dir = output_dir / f"EP{idx_str}"
        video_dir = ep_dir / "video"
        sub_dir = ep_dir / "subtitle"
        video_dir.mkdir(parents=True, exist_ok=True)
        sub_dir.mkdir(parents=True, exist_ok=True)

        ep_mp4 = video_dir / f"{prefix}_EP{idx_str}.mp4"
        ep_srt = sub_dir / f"{prefix}_EP{idx_str}.ko.srt"
        url = f"https://www.youtube.com/watch?v={vid_id}"

        if not ep_mp4.exists():
            print(f"[playlist] Downloading EP{idx_str} video: {title} ({vid_id})")
            cmd = base_cmd + [
                "--no-playlist",
                "--download-archive",
                str(archive_file),
                "-f",
                "bv*[ext=mp4]+ba[ext=m4a]/bv*+ba/b",
                "--merge-output-format",
                "mp4",
                "-o",
                str(video_dir / f"{prefix}_EP{idx_str}.%(ext)s"),
                url,
            ]
            subprocess.run(cmd, check=False)
        else:
            print(f"[playlist] EP{idx_str} video already exists, skipping.")

        if not ep_srt.exists():
            sub_cmd = base_cmd + [
                "--no-playlist",
                "--skip-download",
                "--write-subs",
                "--sub-langs",
                "ko",
                "--sub-format",
                "srt/vtt",
                "--convert-subs",
                "srt",
                "-o",
                str(sub_dir / f"{prefix}_EP{idx_str}.%(ext)s"),
                url,
            ]
            subprocess.run(sub_cmd, check=False)
        else:
            print(f"[playlist] EP{idx_str} Korean subtitle already exists, skipping.")

    print("[playlist] All requested episodes processed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=PLAYLIST_URL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prefix", default="GundamX")
    parser.add_argument("--start", type=int, default=2)
    parser.add_argument("--end", type=int, default=39)
    args = parser.parse_args()
    download_playlist(args.url, args.output_dir, args.prefix, args.start, args.end)


if __name__ == "__main__":
    main()
