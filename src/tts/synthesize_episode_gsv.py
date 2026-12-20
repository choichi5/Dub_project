"""Synthesize a full episode Korean dub using trained per-speaker GPT-SoVITS v2 models (with zero-shot fallback)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

GSV_ROOT = Path(r"C:\Dub\_engines\GPT-SoVITS")
GSV_PY = GSV_ROOT / ".venv" / "Scripts" / "python.exe"
BASE_GPT = GSV_ROOT / "GPT_SoVITS" / "pretrained_models" / "gsv-v2final-pretrained" / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
BASE_SOVITS = GSV_ROOT / "GPT_SoVITS" / "pretrained_models" / "gsv-v2final-pretrained" / "s2G2333k.pth"
API_BASE = "http://127.0.0.1:9880"


def get_ffmpeg_dir() -> str | None:
    ff = shutil.which("ffmpeg")
    if ff:
        return str(Path(ff).parent)
    winget_packages = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    if winget_packages.exists():
        matches = list(winget_packages.rglob("ffmpeg.exe"))
        if matches:
            return str(matches[0].parent)
    return None


def wait_for_api(timeout: float = 120.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(f"{API_BASE}/docs", timeout=2)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def start_api_server() -> subprocess.Popen:
    env = os.environ.copy()
    ff_dir = get_ffmpeg_dir()
    if ff_dir:
        env["PATH"] = ff_dir + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = f"{GSV_ROOT};{GSV_ROOT / 'GPT_SoVITS'}"
    env["PYTHONUTF8"] = "1"
    cmd = [
        str(GSV_PY),
        "api_v2.py",
        "-a",
        "127.0.0.1",
        "-p",
        "9880",
        "-c",
        "GPT_SoVITS/configs/tts_infer.yaml",
    ]
    print("[gsv_ep] Starting GPT-SoVITS api_v2.py...")
    proc = subprocess.Popen(cmd, cwd=str(GSV_ROOT), env=env)
    if not wait_for_api(timeout=150.0):
        proc.kill()
        raise RuntimeError("GPT-SoVITS api_v2.py did not start in time")
    print("[gsv_ep] api_v2.py is ready!")
    return proc


def ensure_valid_ref(ref_wav: Path, ja_prompt: str, spk_info: dict, cache_dir: Path) -> tuple[Path, str]:
    """GPT-SoVITS strictly requires ref audio between 3.0s and 10.0s."""
    info = sf.info(str(ref_wav))
    dur = info.duration
    if 3.1 <= dur <= 9.8:
        return ref_wav, ja_prompt

    # Prefer speaker's cleanest 3~8s best_ref.wav if available
    best_ref = spk_info.get("best_ref")
    if best_ref and Path(best_ref).exists():
        b_dur = sf.info(best_ref).duration
        if 3.1 <= b_dur <= 9.8:
            return Path(best_ref), (spk_info.get("best_ref_text") or "").strip()

    # Fallback: loop short clip with brief pause to >=3.3s, or trim long clip to 9.5s
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_ref = cache_dir / ref_wav.name
    data, sr = sf.read(str(ref_wav), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if dur > 9.8:
        mono = mono[: int(9.5 * sr)]
        sf.write(str(out_ref), mono, sr)
        return out_ref, ja_prompt
    pause = np.zeros(int(0.15 * sr), dtype=np.float32)
    parts = [mono]
    while sum(len(p) for p in parts) / sr < 3.4:
        parts.append(pause)
        parts.append(mono)
    clamped = np.concatenate(parts, axis=0)
    if len(clamped) / sr > 9.5:
        clamped = clamped[: int(9.5 * sr)]
    sf.write(str(out_ref), clamped, sr)
    # Use empty prompt_text when looped so text/audio alignment stays clean
    return out_ref, ""


def set_weights(gpt_path: Path, sovits_path: Path) -> None:
    r1 = requests.get(f"{API_BASE}/set_gpt_weights", params={"weights_path": str(gpt_path.resolve())}, timeout=60)
    r1.raise_for_status()
    r2 = requests.get(f"{API_BASE}/set_sovits_weights", params={"weights_path": str(sovits_path.resolve())}, timeout=60)
    r2.raise_for_status()


def synthesize_episode(
    lines_json: Path,
    refs_dir: Path,
    transcripts_json: Path,
    speakers_index_json: Path,
    out_dir: Path,
    overwrite: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = json.loads(lines_json.read_text(encoding="utf-8"))
    transcripts = json.loads(transcripts_json.read_text(encoding="utf-8"))
    spk_index = json.loads(speakers_index_json.read_text(encoding="utf-8"))["speakers"]

    # Group lines by (is_trained, model_key) so we switch weights minimally
    groups: dict[str, list[dict]] = defaultdict(list)
    for entry in lines:
        if entry.get("keep_original"):
            continue
        text = (entry.get("text") or "").strip()
        if not text:
            continue
        spk_id = entry.get("speaker")
        info = spk_index.get(spk_id, {}) if spk_id else {}
        if info.get("trained") and info.get("gpt_ckpt") and info.get("sovits_pth"):
            groups[spk_id].append(entry)
        else:
            groups["__BASE__"].append(entry)

    proc = start_api_server()
    ref_cache = out_dir.parent / "_clamped_refs"
    generated = 0
    failed = 0
    try:
        for group_key, entries in groups.items():
            if group_key == "__BASE__":
                print(f"[gsv_ep] Loading BASE v2 weights for {len(entries)} zero-shot lines...", flush=True)
                set_weights(BASE_GPT, BASE_SOVITS)
            else:
                info = spk_index[group_key]
                print(f"[gsv_ep] Loading FINE-TUNED weights for {group_key} ({len(entries)} lines)...", flush=True)
                set_weights(Path(info["gpt_ckpt"]), Path(info["sovits_pth"]))

            for entry in entries:
                idx = entry["index"]
                stem = f"line_{idx:04d}"
                out_wav = out_dir / f"{stem}.wav"
                if out_wav.exists() and not overwrite:
                    continue

                ref_wav = refs_dir / f"{stem}.wav"
                if not ref_wav.exists():
                    continue
                ja_prompt = (transcripts.get(stem) or "").strip()
                spk_info = spk_index.get(entry.get("speaker") or "", {})
                valid_ref, valid_prompt = ensure_valid_ref(ref_wav, ja_prompt, spk_info, ref_cache)
                text = entry["text"].strip()

                payload = {
                    "text": text,
                    "text_lang": "ko",
                    "ref_audio_path": str(valid_ref.resolve()),
                    "prompt_text": valid_prompt,
                    "prompt_lang": "ja",
                    "text_split_method": "cut5",
                    "batch_size": 1,
                    "speed_factor": 1.0,
                    "parallel_infer": True,
                    "split_bucket": True,
                    "use_cuda_graph": False,
                    "media_type": "wav",
                    "top_k": 15,
                    "top_p": 1.0,
                    "temperature": 1.0,
                }
                try:
                    resp = requests.post(f"{API_BASE}/tts", json=payload, timeout=120)
                    if resp.status_code != 200 and ja_prompt:
                        # Retry without prompt text if Japanese prompt caused an error
                        payload["prompt_text"] = ""
                        resp = requests.post(f"{API_BASE}/tts", json=payload, timeout=120)
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                    out_wav.write_bytes(resp.content)
                    generated += 1
                    if generated % 20 == 0:
                        print(f"[gsv_ep] Progress: {generated} generated ({failed} failed)", flush=True)
                except Exception as exc:
                    failed += 1
                    print(f"[gsv_ep] WARN {stem} ({group_key}): {exc}", flush=True)
                    if generated == 0 and failed >= 3:
                        raise RuntimeError(f"Aborting early after 3 consecutive initial failures: {exc}") from exc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    print(f"[gsv_ep] DONE! Generated={generated}, Failed={failed} -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--refs-dir", type=Path, required=True)
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument("--speakers-index", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    synthesize_episode(
        lines_json=args.lines,
        refs_dir=args.refs_dir,
        transcripts_json=args.transcripts,
        speakers_index_json=args.speakers_index,
        out_dir=args.out_dir,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
