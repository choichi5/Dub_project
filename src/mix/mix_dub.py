"""Align Korean dubbed lines to subtitle timing, preserve non-dub Japanese vocals, and export stems + MP4."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def find_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path
    winget_packages = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    if winget_packages.exists():
        matches = list(winget_packages.rglob("ffmpeg.exe"))
        if matches:
            return str(matches[0])
    raise FileNotFoundError("ffmpeg.exe not found")


def time_stretch_ffmpeg(src_wav: Path, dst_wav: Path, speed: float, sr: int) -> None:
    """Pitch-preserving time stretch via FFmpeg atempo (supports 0.5..2.0)."""
    ffmpeg = find_ffmpeg()
    speed = max(0.5, min(2.0, speed))
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_wav),
        "-filter:a",
        f"atempo={speed:.4f}",
        "-ar",
        str(sr),
        "-ac",
        "2",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def load_stereo(path: Path, target_sr: int) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != target_sr:
        # Resample via numpy linear interpolation fallback for mismatched TTS sr
        new_len = int(round(len(data) * target_sr / sr))
        old_idx = np.linspace(0, len(data) - 1, num=len(data))
        new_idx = np.linspace(0, len(data) - 1, num=new_len)
        resampled = np.stack(
            [np.interp(new_idx, old_idx, data[:, ch]) for ch in range(2)], axis=1
        )
        return resampled.astype(np.float32)
    return data


def apply_fade(audio: np.ndarray, sr: int, fade_ms: float = 15.0) -> np.ndarray:
    n = min(int(sr * fade_ms / 1000.0), len(audio) // 2)
    if n <= 0:
        return audio
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    out = audio.copy()
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def mix_dub(
    video_path: Path,
    bgm_wav: Path,
    jp_vocals_wav: Path,
    lines_json: Path,
    tts_dir: Path,
    out_dir: Path,
    prefix: str,
    offset_sec: float = 0.0,
    clip_duration: float | None = None,
    max_speed: float = 1.25,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_stretch"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    bgm, sr = sf.read(str(bgm_wav), dtype="float32", always_2d=True)
    jp_vocals = load_stereo(jp_vocals_wav, sr)
    total_len = min(len(bgm), len(jp_vocals))
    bgm = bgm[:total_len]
    jp_vocals = jp_vocals[:total_len]

    kr_dub_track = np.zeros((total_len, 2), dtype=np.float32)
    kept_jp_track = jp_vocals.copy()

    lines = json.loads(lines_json.read_text(encoding="utf-8"))
    end_bound = (offset_sec + clip_duration) if clip_duration else math.inf

    placed = 0
    for entry in lines:
        if entry.get("keep_original"):
            continue
        start = entry["start"]
        end = entry["end"]
        if end <= offset_sec or start >= end_bound:
            continue

        tts_wav = tts_dir / f"line_{entry['index']:04d}.wav"
        if not tts_wav.exists():
            continue

        rel_start = max(0.0, start - offset_sec)
        rel_end = min(total_len / sr, end - offset_sec)
        target_dur = max(0.2, rel_end - rel_start)
        gap = max(0.0, float(entry.get("trailing_gap", 0.0)))
        max_allowed_dur = target_dur + gap

        clip = load_stereo(tts_wav, sr)
        clip_dur = len(clip) / sr

        if clip_dur > target_dur:
            needed_speed = clip_dur / target_dur
            speed = min(max_speed, needed_speed)
            stretched_wav = tmp_dir / f"line_{entry['index']:04d}.wav"
            time_stretch_ffmpeg(tts_wav, stretched_wav, speed, sr)
            clip = load_stereo(stretched_wav, sr)
            clip_dur = len(clip) / sr
            if clip_dur > max_allowed_dur:
                max_samples = int(max_allowed_dur * sr)
                clip = clip[:max_samples]

        clip = apply_fade(clip, sr, fade_ms=12.0)

        s_idx = int(rel_start * sr)
        e_idx = min(total_len, s_idx + len(clip))
        actual_len = e_idx - s_idx
        if actual_len <= 0:
            continue

        # Mute original JP vocal only inside the replaced subtitle window (with smooth fade)
        jp_s = int(rel_start * sr)
        jp_e = min(total_len, int(rel_end * sr))
        fade_n = min(int(sr * 0.02), max(1, (jp_e - jp_s) // 4))
        if jp_e > jp_s:
            kept_jp_track[jp_s:jp_e] = 0.0
            if jp_s - fade_n >= 0:
                kept_jp_track[jp_s - fade_n : jp_s] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
            if jp_e + fade_n <= total_len:
                kept_jp_track[jp_e : jp_e + fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]

        # Match rough loudness of Korean clip to original JP segment RMS (clamped)
        orig_seg = jp_vocals[jp_s:jp_e]
        orig_rms = float(np.sqrt(np.mean(orig_seg**2) + 1e-8))
        clip_rms = float(np.sqrt(np.mean(clip[:actual_len] ** 2) + 1e-8))
        if orig_rms > 0.005 and clip_rms > 0.005:
            gain = max(0.5, min(2.0, orig_rms / clip_rms))
            clip = clip * gain

        kr_dub_track[s_idx:e_idx] += clip[:actual_len]
        placed += 1

    # Soft peak limiter on combined mix
    mixed = bgm + kept_jp_track + kr_dub_track
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        scale = 0.98 / peak
        mixed *= scale
        kr_dub_track *= scale
        kept_jp_track *= scale
        bgm_out = bgm * scale
    else:
        bgm_out = bgm

    # Save stems for SoundCraft / FilmCraft
    bgm_out_path = out_dir / f"{prefix}_BGM+SFX.wav"
    kr_out_path = out_dir / f"{prefix}_한국어더빙.wav"
    jp_out_path = out_dir / f"{prefix}_유지된_일본보컬.wav"
    mix_wav_path = out_dir / f"{prefix}_final_mix.wav"
    out_mp4_path = out_dir / f"{prefix}.mp4"

    sf.write(str(bgm_out_path), bgm_out, sr)
    sf.write(str(kr_out_path), kr_dub_track, sr)
    sf.write(str(jp_out_path), kept_jp_track, sr)
    sf.write(str(mix_wav_path), mixed, sr)

    ffmpeg = find_ffmpeg()
    cmd = [ffmpeg, "-y"]
    if offset_sec > 0:
        cmd += ["-ss", str(offset_sec)]
    cmd += ["-i", str(video_path)]
    if clip_duration is not None:
        cmd += ["-t", str(clip_duration)]
    cmd += [
        "-i",
        str(mix_wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy" if offset_sec == 0 and clip_duration is None else "libx264",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(out_mp4_path),
    ]
    subprocess.run(cmd, check=True)
    print(f"[mix] Placed {placed} Korean lines -> {out_mp4_path}")
    print(f"[mix] Stems saved in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--bgm", type=Path, required=True)
    parser.add_argument("--jp-vocals", type=Path, required=True)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--tts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="GundamX_EP01_Dub")
    parser.add_argument("--offset-sec", type=float, default=0.0)
    parser.add_argument("--clip-duration", type=float, default=None)
    parser.add_argument("--max-speed", type=float, default=1.25)
    args = parser.parse_args()

    mix_dub(
        video_path=args.video,
        bgm_wav=args.bgm,
        jp_vocals_wav=args.jp_vocals,
        lines_json=args.lines,
        tts_dir=args.tts_dir,
        out_dir=args.out_dir,
        prefix=args.prefix,
        offset_sec=args.offset_sec,
        clip_duration=args.clip_duration,
        max_speed=args.max_speed,
    )


if __name__ == "__main__":
    main()
