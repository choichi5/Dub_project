"""Parse Korean SRT subtitles into a structured JSON manifest for dubbing."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TIMESTAMP_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")
NOISE_SYMBOL_RE = re.compile(r"[♪♫★☆◆◇■□●○※]")
MULTI_SPACE_RE = re.compile(r"\s+")
PAREN_ONLY_RE = re.compile(r"^\s*[\(\[（][^)\]）]*[\)\]）]\s*$")


def ts_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def clean_subtitle_text(raw: str) -> str:
    text = TAG_RE.sub("", raw)
    # Remove speaker dash markers at start of lines while joining multi-line captions
    lines = [re.sub(r"^\s*[-–—]\s*", "", ln).strip() for ln in text.splitlines()]
    text = " ".join(ln for ln in lines if ln)
    text = NOISE_SYMBOL_RE.sub("", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def is_lyric_or_sound_note(raw: str, cleaned: str) -> bool:
    if "♪" in raw or "♫" in raw:
        return True
    if not cleaned:
        return True
    if PAREN_ONLY_RE.match(cleaned):
        return True
    return False


def parse_srt(srt_path: Path) -> list[dict]:
    content = srt_path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    entries: list[dict] = []

    for block in blocks:
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        ts_idx = next((i for i, ln in enumerate(lines) if TIMESTAMP_RE.search(ln)), None)
        if ts_idx is None:
            continue
        match = TIMESTAMP_RE.search(lines[ts_idx])
        assert match is not None
        start = ts_to_sec(*match.groups()[:4])
        end = ts_to_sec(*match.groups()[4:])
        raw_text = "\n".join(lines[ts_idx + 1 :])
        cleaned = clean_subtitle_text(raw_text)
        skip_reason = None
        if is_lyric_or_sound_note(raw_text, cleaned):
            skip_reason = "lyric_or_sfx_note"

        entries.append(
            {
                "index": len(entries) + 1,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(max(0.0, end - start), 3),
                "raw_text": raw_text,
                "text": cleaned,
                "keep_original": skip_reason is not None,
                "skip_reason": skip_reason,
            }
        )

    # Compute trailing gap until next subtitle line
    for i, entry in enumerate(entries):
        if i + 1 < len(entries):
            gap = max(0.0, entries[i + 1]["start"] - entry["end"])
        else:
            gap = 5.0
        entry["trailing_gap"] = round(gap, 3)

    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--srt",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "Original/EP01/subtitle/GundamX_EP01.ko.srt",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "Original/EP01/work/lines.json",
    )
    args = parser.parse_args()

    entries = parse_srt(args.srt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")

    dub_count = sum(1 for e in entries if not e["keep_original"])
    keep_count = len(entries) - dub_count
    print(f"[subtitle] Parsed {len(entries)} lines -> {args.out}")
    print(f"[subtitle] Dub lines: {dub_count}, Keep original: {keep_count}")


if __name__ == "__main__":
    main()
