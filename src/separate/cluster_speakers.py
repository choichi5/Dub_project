"""Automatic cross-episode speaker clustering using CAM++ ONNX embeddings."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

DEFAULT_CAMPPLUS = Path(
    r"C:\Dub\_engines\CosyVoice\pretrained_models\Fun-CosyVoice3-0.5B\campplus.onnx"
)
DEFAULT_SPEAKERS_DIR = Path(__file__).resolve().parents[2] / "models" / "speakers"


def load_16k_mono(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        new_len = max(1, int(round(len(mono) * 16000 / sr)))
        mono = np.interp(
            np.linspace(0, len(mono) - 1, new_len),
            np.linspace(0, len(mono) - 1, len(mono)),
            mono,
        ).astype(np.float32)
    return mono


def extract_fbank(wav: np.ndarray, sr: int = 16000, n_mels: int = 80) -> np.ndarray:
    """Exact Kaldi fbank matching CAM++ ONNX input (1, T, 80)."""
    import torch
    import torchaudio.compliance.kaldi as kaldi

    if len(wav) < 400:
        wav = np.pad(wav, (0, 400 - len(wav)))
    waveform = torch.from_numpy(wav).unsqueeze(0)
    feat = kaldi.fbank(waveform, num_mel_bins=n_mels, dither=0.0, sample_frequency=sr)
    feat = feat - feat.mean(dim=0, keepdim=True)
    return feat.unsqueeze(0).numpy().astype(np.float32)


def l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def load_index(speakers_dir: Path) -> dict:
    idx_path = speakers_dir / "speakers_index.json"
    if idx_path.exists():
        return json.loads(idx_path.read_text(encoding="utf-8"))
    return {"next_id": 1, "speakers": {}}


def save_index(speakers_dir: Path, index: dict) -> None:
    speakers_dir.mkdir(parents=True, exist_ok=True)
    (speakers_dir / "speakers_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def cluster_episode(
    episode_tag: str,
    refs_dir: Path,
    transcripts_json: Path,
    lines_json: Path,
    speakers_dir: Path,
    campplus_onnx: Path,
    sim_threshold: float = 0.62,
    train_threshold_sec: float = 30.0,
) -> None:
    speakers_dir.mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(str(campplus_onnx), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    index = load_index(speakers_dir)
    centroids: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for spk_id, info in index["speakers"].items():
        c_path = speakers_dir / spk_id / "centroid.npy"
        if c_path.exists():
            centroids[spk_id] = l2_norm(np.load(str(c_path)))
            counts[spk_id] = int(info.get("clip_count", 1))

    transcripts = json.loads(transcripts_json.read_text(encoding="utf-8"))
    lines = json.loads(lines_json.read_text(encoding="utf-8"))
    line_map = {f"line_{e['index']:04d}": e for e in lines}

    assignments: dict[str, str] = {}
    for wav_path in sorted(refs_dir.glob("*.wav")):
        stem = wav_path.stem
        wav = load_16k_mono(wav_path)
        dur = len(wav) / 16000.0
        if dur < 0.5:
            continue
        ja_text = (transcripts.get(stem) or "").strip()
        feat = extract_fbank(wav)
        emb = l2_norm(sess.run(None, {input_name: feat})[0].reshape(-1).astype(np.float32))

        best_spk = None
        best_sim = -1.0
        for spk_id, c in centroids.items():
            s = cosine(emb, c)
            if s > best_sim:
                best_sim = s
                best_spk = spk_id

        if best_spk is not None and best_sim >= sim_threshold:
            spk_id = best_spk
            n = counts.get(spk_id, 1)
            centroids[spk_id] = l2_norm((centroids[spk_id] * n + emb) / (n + 1))
            counts[spk_id] = n + 1
        else:
            spk_id = f"spk_{index['next_id']:02d}"
            index["next_id"] += 1
            centroids[spk_id] = emb
            counts[spk_id] = 1
            index["speakers"][spk_id] = {
                "clip_count": 0,
                "total_sec": 0.0,
                "ready_for_train": False,
                "trained": False,
                "gpt_ckpt": None,
                "sovits_pth": None,
                "best_ref": None,
            }

        spk_dir = speakers_dir / spk_id
        ds_dir = spk_dir / "dataset"
        (spk_dir / "weights").mkdir(parents=True, exist_ok=True)
        ds_dir.mkdir(parents=True, exist_ok=True)

        dst_wav = ds_dir / f"{episode_tag}_{stem}.wav"
        shutil.copy2(str(wav_path), str(dst_wav))

        # Append GPT-SoVITS list line when Japanese transcript looks non-empty
        if ja_text:
            list_path = spk_dir / "list.txt"
            with list_path.open("a", encoding="utf-8") as f:
                f.write(f"{dst_wav.resolve()}|{spk_id}|JA|{ja_text}\n")

        info = index["speakers"][spk_id]
        info["clip_count"] = info.get("clip_count", 0) + 1
        info["total_sec"] = round(info.get("total_sec", 0.0) + dur, 2)
        info["ready_for_train"] = info["total_sec"] >= train_threshold_sec

        # Prefer a clean 3.0~8.0s clip as best_ref.wav
        if 2.8 <= dur <= 8.0 and (not info.get("best_ref") or not Path(info["best_ref"]).exists()):
            best_ref_path = spk_dir / "best_ref.wav"
            shutil.copy2(str(wav_path), str(best_ref_path))
            info["best_ref"] = str(best_ref_path.resolve())
            info["best_ref_text"] = ja_text

        assignments[stem] = spk_id
        if stem in line_map:
            line_map[stem]["speaker"] = spk_id

    for spk_id, c in centroids.items():
        spk_dir = speakers_dir / spk_id
        spk_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(spk_dir / "centroid.npy"), c)

    save_index(speakers_dir, index)
    lines_json.write_text(json.dumps(lines, ensure_ascii=False, indent=2), encoding="utf-8")

    ready = [k for k, v in index["speakers"].items() if v.get("ready_for_train")]
    print(f"[cluster] Assigned {len(assignments)} clips across {len(index['speakers'])} total speakers.")
    print(f"[cluster] Ready for GPT-SoVITS fine-tuning (>={train_threshold_sec}s): {len(ready)} speakers -> {ready}")
    for spk_id, info in sorted(index["speakers"].items(), key=lambda x: -x[1]["total_sec"]):
        print(f"  {spk_id}: {info['clip_count']:3d} clips, {info['total_sec']:6.1f}s, ready={info['ready_for_train']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True, help="Episode tag e.g. EP01")
    parser.add_argument("--refs-dir", type=Path, required=True)
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--speakers-dir", type=Path, default=DEFAULT_SPEAKERS_DIR)
    parser.add_argument("--campplus", type=Path, default=DEFAULT_CAMPPLUS)
    parser.add_argument("--sim-threshold", type=float, default=0.62)
    parser.add_argument("--train-threshold-sec", type=float, default=30.0)
    args = parser.parse_args()

    cluster_episode(
        episode_tag=args.episode,
        refs_dir=args.refs_dir,
        transcripts_json=args.transcripts,
        lines_json=args.lines,
        speakers_dir=args.speakers_dir,
        campplus_onnx=args.campplus,
        sim_threshold=args.sim_threshold,
        train_threshold_sec=args.train_threshold_sec,
    )


if __name__ == "__main__":
    main()
