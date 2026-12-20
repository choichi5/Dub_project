"""Create 3 fast ~30-second Korean dub demo clips from Gundam X EP01."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import soundfile as sf

# Ensure sibling mix_dub.py is importable when executed directly.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from mix_dub import mix_dub  # noqa: E402

REPO_ROOT = Path(r"C:\Dub\GundamX")
DEFAULT_VIDEO = REPO_ROOT / "Original" / "EP01" / "video" / "GundamX_EP01.mp4"
DEFAULT_BGM = REPO_ROOT / "Original" / "EP01" / "work" / "full" / "demucs" / "htdemucs" / "original_audio" / "no_vocals.wav"
DEFAULT_JP = REPO_ROOT / "Original" / "EP01" / "work" / "full" / "demucs" / "htdemucs" / "original_audio" / "vocals.wav"
DEFAULT_LINES = REPO_ROOT / "Original" / "EP01" / "work" / "lines.json"
DEFAULT_TTS_DIR = REPO_ROOT / "Original" / "EP01" / "work" / "full" / "tts_gsv"
DEFAULT_SPEAKERS = REPO_ROOT / "models" / "speakers" / "speakers_index.json"
DEFAULT_OUT_ROOT = REPO_ROOT / "Dub" / "EP01" / "samples"

# Three distinct ~30s showcase windows:
# - demo_01: Opening narration (spk_01 fine-tuned, all lines already generated)
# - demo_02: Lively street speech / multi-speaker transition (spk_06 + spk_01)
# - demo_03: Multi-speaker dialogue (spk_06, spk_22, spk_33 fine-tuned + zero-shot speakers)
DEMOS = [
    {
        "name": "demo_01",
        "title": "Opening Narration (spk_01)",
        "offset_sec": 14.0,
        "duration_sec": 34.5,
    },
    {
        "name": "demo_02",
        "title": "Newtype Soldier Pitch (spk_06 + spk_01)",
        "offset_sec": 288.0,
        "duration_sec": 31.0,
    },
    {
        "name": "demo_03",
        "title": "Mobile Suit Negotiation (spk_06 + spk_22 + spk_33 + base)",
        "offset_sec": 480.0,
        "duration_sec": 31.5,
    },
]


def get_window_lines(lines: list[dict], offset_sec: float, duration_sec: float) -> list[dict]:
    end_bound = offset_sec + duration_sec
    return [
        entry
        for entry in lines
        if not entry.get("keep_original")
        and (entry.get("text") or "").strip()
        and entry["end"] > offset_sec
        and entry["start"] < end_bound
    ]


def slice_audio(src_wav: Path, dst_wav: Path, offset_sec: float, duration_sec: float) -> None:
    info = sf.info(str(src_wav))
    sr = info.samplerate
    start_frame = max(0, int(round(offset_sec * sr)))
    num_frames = max(1, int(round(duration_sec * sr)))
    data, read_sr = sf.read(
        str(src_wav),
        start=start_frame,
        frames=num_frames,
        dtype="float32",
        always_2d=True,
    )
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), data, read_sr)


def print_plan(lines: list[dict], tts_dir: Path, speakers: dict) -> list[dict]:
    trained = {k for k, v in speakers.items() if v.get("trained")}
    needed_map: dict[int, dict] = {}
    for demo in DEMOS:
        win = get_window_lines(lines, demo["offset_sec"], demo["duration_sec"])
        done = [e for e in win if (tts_dir / f"line_{e['index']:04d}.wav").exists()]
        miss = [e for e in win if e not in done]
        for e in miss:
            needed_map[e["index"]] = e
        spks = sorted({e.get("speaker") or "None" for e in win})
        tr_spks = [s for s in spks if s in trained]
        end_sec = demo["offset_sec"] + demo["duration_sec"]
        print(
            f"[{demo['name']}] {demo['title']} | "
            f"{demo['offset_sec']:.1f}s-{end_sec:.1f}s ({demo['duration_sec']:.1f}s) | "
            f"lines={len(win)} (done={len(done)}, missing={len(miss)}) | "
            f"speakers={spks} (trained={tr_spks})"
        )
    needed = [needed_map[k] for k in sorted(needed_map)]
    print(f"[plan] Total unique missing lines across 3 demos: {len(needed)}")
    return needed


def run_mix(
    video_path: Path,
    bgm_wav: Path,
    jp_wav: Path,
    lines_json: Path,
    tts_dir: Path,
    out_root: Path,
) -> None:
    for demo in DEMOS:
        name = demo["name"]
        offset = demo["offset_sec"]
        dur = demo["duration_sec"]
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Slice BGM and JP vocals to match the video offset/duration because
        # mix_dub.py only applies offset_sec/clip_duration to the video stream.
        slice_dir = out_dir / "_src_slice"
        bgm_slice = slice_dir / "bgm.wav"
        jp_slice = slice_dir / "jp_vocals.wav"
        slice_audio(bgm_wav, bgm_slice, offset, dur)
        slice_audio(jp_wav, jp_slice, offset, dur)

        print(f"\n[make_demos] Mixing {name} ({offset:.1f}s, {dur:.1f}s) -> {out_dir}")
        mix_dub(
            video_path=video_path,
            bgm_wav=bgm_slice,
            jp_vocals_wav=jp_slice,
            lines_json=lines_json,
            tts_dir=tts_dir,
            out_dir=out_dir,
            prefix=f"GundamX_EP01_{name}",
            offset_sec=offset,
            clip_duration=dur,
        )

        # Remove temporary sliced source audio to keep sample folders clean
        if slice_dir.exists():
            shutil.rmtree(slice_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--bgm", type=Path, default=DEFAULT_BGM)
    parser.add_argument("--jp-vocals", type=Path, default=DEFAULT_JP)
    parser.add_argument("--lines", type=Path, default=DEFAULT_LINES)
    parser.add_argument("--tts-dir", type=Path, default=DEFAULT_TTS_DIR)
    parser.add_argument("--speakers-index", type=Path, default=DEFAULT_SPEAKERS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--list", action="store_true", help="Print demo windows and missing lines only.")
    parser.add_argument("--write-subset-lines", type=Path, default=None, help="Write missing lines subset JSON.")
    parser.add_argument("--mix", action="store_true", help="Mix all 3 demo videos and stems.")
    args = parser.parse_args()

    lines = json.loads(args.lines.read_text(encoding="utf-8"))
    speakers = json.loads(args.speakers_index.read_text(encoding="utf-8"))["speakers"]
    needed = print_plan(lines, args.tts_dir, speakers)

    if args.write_subset_lines is not None:
        args.write_subset_lines.parent.mkdir(parents=True, exist_ok=True)
        args.write_subset_lines.write_text(
            json.dumps(needed, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[plan] Wrote {len(needed)} missing lines -> {args.write_subset_lines}")

    if args.mix:
        run_mix(
            video_path=args.video,
            bgm_wav=args.bgm,
            jp_wav=args.jp_vocals,
            lines_json=args.lines,
            tts_dir=args.tts_dir,
            out_root=args.out_root,
        )


if __name__ == "__main__":
    main()
