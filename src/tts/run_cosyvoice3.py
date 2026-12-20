"""Synthesize Korean dubbed lines using Fun-CosyVoice 3.0 with Whisper prompt transcripts and duration retry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

# torchaudio 2.11 defaults to torchcodec; patch load() to use soundfile directly.
def _sf_load(uri, *args, **kwargs):
    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr

torchaudio.load = _sf_load

COSYVOICE_DIR = Path(r"C:\Dub\_engines\CosyVoice")
DEFAULT_MODEL_DIR = COSYVOICE_DIR / "pretrained_models" / "Fun-CosyVoice3-0.5B"


def ensure_paths() -> None:
    for p in (COSYVOICE_DIR, COSYVOICE_DIR / "third_party" / "Matcha-TTS"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def run_cosyvoice3(
    lines_json: Path,
    refs_dir: Path,
    out_dir: Path,
    model_dir: Path,
    prompt_texts_json: Path | None = None,
    offset_sec: float = 0.0,
    clip_duration: float | None = None,
    max_retries: int = 4,
    overwrite: bool = False,
) -> None:
    ensure_paths()
    from cosyvoice.cli.cosyvoice import AutoModel

    prompt_map: dict[str, str] = {}
    if prompt_texts_json and prompt_texts_json.exists():
        prompt_map = json.loads(prompt_texts_json.read_text(encoding="utf-8"))
        print(f"[cosyvoice3] Loaded {len(prompt_map)} Japanese prompt transcripts from {prompt_texts_json.name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cosyvoice3] Loading model from {model_dir}...")
    cosyvoice = AutoModel(model_dir=str(model_dir))
    # transformers 5.x loads Qwen2 in bfloat16 by default; align dtype with fp32 inference path.
    if hasattr(cosyvoice.model, "llm") and hasattr(cosyvoice.model.llm, "llm"):
        cosyvoice.model.llm.llm.model.float()
    sr = cosyvoice.sample_rate

    lines = json.loads(lines_json.read_text(encoding="utf-8"))
    end_bound = (offset_sec + clip_duration) if clip_duration is not None else float("inf")

    generated = 0
    for entry in lines:
        if entry.get("keep_original"):
            continue
        if entry["end"] <= offset_sec or entry["start"] >= end_bound:
            continue

        idx = entry["index"]
        stem = f"line_{idx:04d}"
        ref_wav = refs_dir / f"{stem}.wav"
        out_wav = out_dir / f"{stem}.wav"
        if not ref_wav.exists():
            print(f"[cosyvoice3] Skipping {stem}: missing ref")
            continue
        if out_wav.exists() and not overwrite:
            print(f"[cosyvoice3] Skipping {stem}: already exists")
            continue

        text = entry["text"].strip()
        if not text:
            continue

        orig_dur = max(0.5, float(entry["duration"]))
        ja_text = prompt_map.get(stem, "").strip()
        use_zero_shot = bool(ja_text)

        min_ok = max(0.35, orig_dur * 0.40)
        max_ok = max(orig_dur * 1.85, orig_dur + 1.2)

        best_audio = None
        best_err = float("inf")
        best_dur = 0.0

        for attempt in range(1, max_retries + 1):
            torch.manual_seed(42 + idx * 17 + attempt * 101)
            chunks = []
            if use_zero_shot:
                prompt = f"You are a helpful assistant.<|endofprompt|>{ja_text}"
                mode = "zero_shot"
                gen = cosyvoice.inference_zero_shot(text, prompt, str(ref_wav), stream=False)
            else:
                prompt = f"You are a helpful assistant.<|endofprompt|>{text}"
                mode = "cross_lingual"
                gen = cosyvoice.inference_cross_lingual(prompt, str(ref_wav), stream=False)

            for out in gen:
                wav_tensor = out["tts_speech"]
                chunks.append(wav_tensor.squeeze(0).detach().cpu().numpy())

            if not chunks:
                continue
            cand = np.concatenate(chunks, axis=0)
            dur = len(cand) / sr
            err = abs(dur - orig_dur) / orig_dur

            if err < best_err:
                best_audio = cand
                best_err = err
                best_dur = dur

            ok = min_ok <= dur <= max_ok
            print(f"[cosyvoice3] {stem} ({mode}, try {attempt}/{max_retries}): {dur:.2f}s vs orig {orig_dur:.2f}s [{'OK' if ok else 'RETRY'}]")
            if ok:
                break

        if best_audio is not None:
            sf.write(str(out_wav), best_audio, sr)
            print(f"[cosyvoice3] Saved {stem}.wav ({best_dur:.2f}s) | {text}")
            generated += 1

    print(f"[cosyvoice3] Done! Generated {generated} clips -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--refs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--prompt-texts", type=Path, default=None, help="JSON mapping line_XXXX -> Japanese transcript")
    parser.add_argument("--offset-sec", type=float, default=0.0)
    parser.add_argument("--clip-duration", type=float, default=None)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_cosyvoice3(
        lines_json=args.lines,
        refs_dir=args.refs_dir,
        out_dir=args.out_dir,
        model_dir=args.model_dir,
        prompt_texts_json=args.prompt_texts,
        offset_sec=args.offset_sec,
        clip_duration=args.clip_duration,
        max_retries=args.max_retries,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
