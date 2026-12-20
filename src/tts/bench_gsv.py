"""Benchmark GPT-SoVITS v2 SoVITS vocoder latency across inference/precision/cuDNN configs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

GSV_ROOT = Path(r"C:\Dub\_engines\GPT-SoVITS")
REPO_ROOT = Path(r"C:\Dub\GundamX")


def setup_env() -> None:
    os.chdir(GSV_ROOT)
    sys.path.insert(0, str(GSV_ROOT))
    sys.path.insert(0, str(GSV_ROOT / "GPT_SoVITS"))

    # Add ffmpeg from WinGet if needed
    winget = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    if winget.exists():
        matches = list(winget.rglob("ffmpeg.exe"))
        if matches:
            ff_dir = str(matches[0].parent)
            os.environ["PATH"] = ff_dir + os.pathsep + os.environ.get("PATH", "")

    from tools.portable_runtime import activate as activate_portable_runtime
    activate_portable_runtime(change_cwd=True)

    import torch
    import torchaudio

    def _sf_load(uri, *args, **kwargs):
        data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    torchaudio.load = _sf_load


def load_test_items(lines_json: Path, refs_dir: Path, transcripts_json: Path, indices: list[int]) -> list[dict]:
    lines = {e["index"]: e for e in json.loads(lines_json.read_text(encoding="utf-8"))}
    transcripts = json.loads(transcripts_json.read_text(encoding="utf-8"))
    items = []
    for idx in indices:
        e = lines[idx]
        stem = f"line_{idx:04d}"
        ref_wav = refs_dir / f"{stem}.wav"
        dur = sf.info(str(ref_wav)).duration
        prompt_text = (transcripts.get(stem) or "").strip()
        if not (3.1 <= dur <= 9.8):
            # Use spk_01 best_ref if out of range
            ref_wav = REPO_ROOT / "models/speakers/spk_01/best_ref.wav"
            prompt_text = "一つのコロニーの独立運動に端を走った紛争"
        items.append({
            "stem": stem,
            "text": e["text"].strip(),
            "ref_wav": str(ref_wav.resolve()),
            "prompt_text": prompt_text,
            "dur": dur,
        })
    return items


def run_benchmark(
    configs_to_test: list[dict],
    items: list[dict],
    gpt_ckpt: Path,
    sovits_pth: Path,
    save_dir: Path | None = None,
) -> list[dict]:
    import torch
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    config_path = str(GSV_ROOT / "GPT_SoVITS" / "configs" / "tts_infer.yaml")
    tts_config = TTS_Config(config_path)
    tts_pipeline = TTS(tts_config)
    tts_pipeline.init_t2s_weights(str(gpt_ckpt.resolve()))
    tts_pipeline.init_vits_weights(str(sovits_pth.resolve()))

    # Monkey-patch vits_model.decode to measure exact vocoder time with cuda.synchronize()
    decode_times: list[float] = []
    orig_decode = tts_pipeline.vits_model.decode

    def timed_decode(*args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_decode(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        decode_times.append(time.perf_counter() - t0)
        return out

    tts_pipeline.vits_model.decode = timed_decode

    current_half = tts_pipeline.configs.is_half
    results = []

    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    for cfg in configs_to_test:
        name = cfg["name"]
        is_half = cfg.get("is_half", True)
        parallel_infer = cfg.get("parallel_infer", True)
        split_bucket = cfg.get("split_bucket", True)
        cudnn_enabled = cfg.get("cudnn_enabled", True)
        cudnn_benchmark = cfg.get("cudnn_benchmark", False)
        use_cuda_graph = cfg.get("use_cuda_graph", True)
        batch_size = cfg.get("batch_size", 1)
        compile_vits = cfg.get("compile_vits", False)

        if is_half != current_half:
            tts_pipeline.enable_half_precision(is_half, save=False)
            current_half = is_half
            # Re-bind timed_decode just in case
            if tts_pipeline.vits_model.decode is not timed_decode:
                orig_decode = tts_pipeline.vits_model.decode
                tts_pipeline.vits_model.decode = timed_decode

        torch.backends.cudnn.enabled = cudnn_enabled
        torch.backends.cudnn.benchmark = cudnn_benchmark

        print(f"\n=== CONFIG: {name} (half={is_half}, par={parallel_infer}, bucket={split_bucket}, cudnn={cudnn_enabled}, bench={cudnn_benchmark}, cg={use_cuda_graph}, bs={batch_size}) ===", flush=True)

        for item in items:
            decode_times.clear()
            torch.cuda.reset_peak_memory_stats()
            inputs = {
                "text": item["text"],
                "text_lang": "ko",
                "ref_audio_path": item["ref_wav"],
                "prompt_text": item["prompt_text"],
                "prompt_lang": "ja",
                "text_split_method": "cut5",
                "batch_size": batch_size,
                "split_bucket": split_bucket,
                "speed_factor": 1.0,
                "parallel_infer": parallel_infer,
                "use_cuda_graph": use_cuda_graph,
                "top_k": 15,
                "top_p": 1.0,
                "temperature": 1.0,
                "seed": 42,
            }
            t_start = time.perf_counter()
            sr = 32000
            chunks = []
            for s, audio in tts_pipeline.run(inputs):
                sr = s
                chunks.append(audio)
            t_total = time.perf_counter() - t_start
            wav = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.int16)
            audio_sec = len(wav) / sr if sr else 0.0
            vits_sec = sum(decode_times)
            vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            rtf = t_total / audio_sec if audio_sec > 0 else float("inf")

            row = {
                "config": name,
                "line": item["stem"],
                "is_half": is_half,
                "parallel_infer": parallel_infer,
                "split_bucket": split_bucket,
                "cudnn_enabled": cudnn_enabled,
                "cudnn_benchmark": cudnn_benchmark,
                "use_cuda_graph": use_cuda_graph,
                "vits_sec": round(vits_sec, 4),
                "total_sec": round(t_total, 4),
                "audio_sec": round(audio_sec, 3),
                "rtf": round(rtf, 3),
                "vram_mb": round(vram_mb, 1),
                "decode_calls": len(decode_times),
            }
            results.append(row)
            print(f"  {item['stem']}: total={row['total_sec']:.3f}s | vits={row['vits_sec']:.3f}s ({row['decode_calls']} calls) | audio={row['audio_sec']:.2f}s | RTF={row['rtf']:.2f} | VRAM={row['vram_mb']:.0f}MB", flush=True)

            if save_dir:
                out_p = save_dir / f"{name}_{item['stem']}.wav"
                sf.write(str(out_p), wav, sr)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--speaker", default="spk_01")
    parser.add_argument("--configs", type=str, nargs="*", default=None,
                        help="Subset of config names to run")
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    setup_env()

    lines_json = REPO_ROOT / "Original/EP01/work/lines.json"
    refs_dir = REPO_ROOT / "Original/EP01/work/full/refs"
    transcripts_json = REPO_ROOT / "Original/EP01/work/full/refs_ja.json"
    spk_index = json.loads((REPO_ROOT / "models/speakers/speakers_index.json").read_text(encoding="utf-8"))["speakers"]
    spk = spk_index[args.speaker]
    gpt_ckpt = Path(spk["gpt_ckpt"])
    sovits_pth = Path(spk["sovits_pth"])

    items = load_test_items(lines_json, refs_dir, transcripts_json, args.indices)
    print(f"Loaded {len(items)} test items using {args.speaker} weights:")
    for it in items:
        print(f"  {it['stem']}: dur={it['dur']:.2f}s | text={it['text'][:40]}")

    all_configs = [
        {"name": "default_half_par", "is_half": True, "parallel_infer": True, "split_bucket": True, "cudnn_enabled": True, "cudnn_benchmark": False},
        {"name": "half_nopar", "is_half": True, "parallel_infer": False, "split_bucket": True, "cudnn_enabled": True, "cudnn_benchmark": False},
        {"name": "half_nobucket", "is_half": True, "parallel_infer": True, "split_bucket": False, "cudnn_enabled": True, "cudnn_benchmark": False},
        {"name": "half_nocudnn", "is_half": True, "parallel_infer": True, "split_bucket": True, "cudnn_enabled": False, "cudnn_benchmark": False},
        {"name": "half_cudnn_bench", "is_half": True, "parallel_infer": True, "split_bucket": True, "cudnn_enabled": True, "cudnn_benchmark": True},
        {"name": "fp32_par", "is_half": False, "parallel_infer": True, "split_bucket": True, "cudnn_enabled": True, "cudnn_benchmark": False},
        {"name": "fp32_nocudnn", "is_half": False, "parallel_infer": True, "split_bucket": True, "cudnn_enabled": False, "cudnn_benchmark": False},
        {"name": "fp32_nopar_nobucket", "is_half": False, "parallel_infer": False, "split_bucket": False, "cudnn_enabled": True, "cudnn_benchmark": False},
    ]
    if args.configs:
        wanted = set(args.configs)
        all_configs = [c for c in all_configs if c["name"] in wanted]

    results = run_benchmark(all_configs, items, gpt_ckpt, sovits_pth, save_dir=args.save_dir)

    print("\n=== SUMMARY TABLE ===")
    print(f"{'config':<22} {'line':<10} {'total_s':>8} {'vits_s':>8} {'audio_s':>8} {'RTF':>6} {'VRAM_MB':>8}")
    for r in results:
        print(f"{r['config']:<22} {r['line']:<10} {r['total_sec']:>8.3f} {r['vits_sec']:>8.3f} {r['audio_sec']:>8.2f} {r['rtf']:>6.2f} {r['vram_mb']:>8.1f}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
