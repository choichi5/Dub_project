"""Headless GPT-SoVITS v2 few-shot fine-tuning pipeline for auto-clustered spk_XX speakers."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml

GSV_ROOT = Path(r"C:\Dub\_engines\GPT-SoVITS")
GSV_PY = GSV_ROOT / ".venv" / "Scripts" / "python.exe"
PRETRAINED = GSV_ROOT / "GPT_SoVITS" / "pretrained_models"
BERT_DIR = PRETRAINED / "chinese-roberta-wwm-ext-large"
HUBERT_DIR = PRETRAINED / "chinese-hubert-base"
S1_PRETRAINED = PRETRAINED / "gsv-v2final-pretrained" / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
S2G_PRETRAINED = PRETRAINED / "gsv-v2final-pretrained" / "s2G2333k.pth"
S2D_PRETRAINED = PRETRAINED / "gsv-v2final-pretrained" / "s2D2333k.pth"
S2_BASE_CFG = GSV_ROOT / "GPT_SoVITS" / "configs" / "s2.json"
S1_BASE_CFG = GSV_ROOT / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml"

DEFAULT_SPEAKERS_DIR = Path(__file__).resolve().parents[2] / "models" / "speakers"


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


def run_step(name: str, cmd: list[str], env: dict[str, str], cwd: Path = GSV_ROOT) -> None:
    print(f"[train] === {name} ===")
    subprocess.run(cmd, env=env, cwd=str(cwd), check=True)


def concat_part_file(opt_dir: Path, prefix: str, out_name: str, is_tsv: bool = True) -> None:
    ext = ".tsv" if is_tsv else ".txt"
    part_path = opt_dir / f"{prefix}-0{ext}"
    if not part_path.exists():
        part_path = opt_dir / f"{prefix}-0.txt"
    out_path = opt_dir / out_name
    if not part_path.exists():
        raise FileNotFoundError(f"Expected part file missing: {part_path}")
    text = part_path.read_text(encoding="utf-8")
    if is_tsv:
        header = "item_name\tsemantic_audio\n" if "semantic" in out_name else ""
        if header and not text.startswith("item_name"):
            text = header + text
    out_path.write_text(text, encoding="utf-8")


def train_speaker(
    spk_id: str,
    speakers_dir: Path,
    s2_epochs: int = 8,
    s1_epochs: int = 15,
    batch_size: int = 4,
) -> None:
    spk_dir = speakers_dir / spk_id
    list_path = spk_dir / "list.txt"
    if not list_path.exists():
        raise FileNotFoundError(f"Missing dataset list: {list_path}")

    exp_name = f"gundamx_{spk_id}"
    opt_dir = GSV_ROOT / "logs" / exp_name
    opt_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = spk_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    ff_dir = get_ffmpeg_dir()
    if ff_dir:
        env["PATH"] = ff_dir + os.pathsep + env.get("PATH", "")
    env.update(
        {
            "inp_text": str(list_path.resolve()),
            "inp_wav_dir": "",
            "exp_name": exp_name,
            "i_part": "0",
            "all_parts": "1",
            "_CUDA_VISIBLE_DEVICES": "0",
            "opt_dir": str(opt_dir.resolve()),
            "bert_pretrained_dir": str(BERT_DIR.resolve()),
            "cnhubert_base_dir": str(HUBERT_DIR.resolve()),
            "pretrained_s2G": str(S2G_PRETRAINED.resolve()),
            "s2config_path": str(S2_BASE_CFG.resolve()),
            "is_half": "True",
            "version": "v2",
            "PYTHONPATH": f"{GSV_ROOT};{GSV_ROOT / 'GPT_SoVITS'}",
            "PYTHONUTF8": "1",
        }
    )

    # 1. Text / phoneme + BERT
    run_step("1-get-text", [str(GSV_PY), "GPT_SoVITS/prepare_datasets/1-get-text.py"], env)
    concat_part_file(opt_dir, "2-name2text", "2-name2text.txt", is_tsv=False)

    # 2. HuBERT + 32kHz WAV
    run_step("2-get-hubert-wav32k", [str(GSV_PY), "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"], env)

    # 3. Semantic tokens
    run_step("3-get-semantic", [str(GSV_PY), "GPT_SoVITS/prepare_datasets/3-get-semantic.py"], env)
    concat_part_file(opt_dir, "6-name2semantic", "6-name2semantic.tsv", is_tsv=True)

    # 4. SoVITS (s2) fine-tuning
    s2_cfg = json.loads(S2_BASE_CFG.read_text(encoding="utf-8"))
    s2_cfg["train"]["batch_size"] = batch_size
    s2_cfg["train"]["epochs"] = s2_epochs
    s2_cfg["train"]["fp16_run"] = True
    s2_cfg["train"]["text_low_lr_rate"] = 0.4
    s2_cfg["train"]["pretrained_s2G"] = str(S2G_PRETRAINED.resolve())
    s2_cfg["train"]["pretrained_s2D"] = str(S2D_PRETRAINED.resolve())
    s2_cfg["train"]["if_save_latest"] = True
    s2_cfg["train"]["if_save_every_weights"] = True
    s2_cfg["train"]["save_every_epoch"] = max(1, s2_epochs)
    s2_cfg["train"]["gpu_numbers"] = "0"
    s2_cfg["data"]["exp_dir"] = str(opt_dir.resolve())
    s2_cfg["s2_ckpt_dir"] = str(opt_dir.resolve())
    s2_cfg["save_weight_dir"] = str((GSV_ROOT / "SoVITS_weights_v2").resolve())
    s2_cfg["name"] = exp_name
    s2_cfg["version"] = "v2"
    s2_cfg["model"]["version"] = "v2"
    (GSV_ROOT / "SoVITS_weights_v2").mkdir(parents=True, exist_ok=True)
    (opt_dir / "logs_s2_v2").mkdir(parents=True, exist_ok=True)
    s2_cfg_path = opt_dir / "s2_train.json"
    s2_cfg_path.write_text(json.dumps(s2_cfg, indent=2), encoding="utf-8")

    existing_s2 = sorted((GSV_ROOT / "SoVITS_weights_v2").glob(f"{exp_name}*.pth"))
    if existing_s2:
        print(f"[train] Skipping s2_train (already exists): {existing_s2[-1].name}")
    else:
        run_step(
            "s2_train (SoVITS)",
            [str(GSV_PY), "GPT_SoVITS/s2_train.py", "--config", str(s2_cfg_path.resolve())],
            env,
        )

    # 5. GPT (s1) fine-tuning
    s1_cfg = yaml.safe_load(S1_BASE_CFG.read_text(encoding="utf-8"))
    s1_cfg["train"]["batch_size"] = batch_size
    s1_cfg["train"]["epochs"] = s1_epochs
    s1_cfg["train"]["half_weights_save_dir"] = str((GSV_ROOT / "GPT_weights_v2").resolve())
    s1_cfg["train"]["exp_name"] = exp_name
    s1_cfg["train"]["save_every_n_epoch"] = max(1, s1_epochs)
    s1_cfg["train"]["if_save_latest"] = True
    s1_cfg["train"]["if_save_every_weights"] = True
    s1_cfg["train"]["if_dpo"] = False
    s1_cfg["pretrained_s1"] = str(S1_PRETRAINED.resolve())
    s1_cfg["train_semantic_path"] = str((opt_dir / "6-name2semantic.tsv").resolve())
    s1_cfg["train_phoneme_path"] = str((opt_dir / "2-name2text.txt").resolve())
    s1_cfg["output_dir"] = str((opt_dir / "logs_s1").resolve())
    s1_cfg["data"]["num_workers"] = 0
    (GSV_ROOT / "GPT_weights_v2").mkdir(parents=True, exist_ok=True)
    (opt_dir / "logs_s1").mkdir(parents=True, exist_ok=True)
    s1_cfg_path = opt_dir / "s1_train.yaml"
    s1_cfg_path.write_text(yaml.safe_dump(s1_cfg, sort_keys=False), encoding="utf-8")

    run_step(
        "s1_train (GPT)",
        [str(GSV_PY), "GPT_SoVITS/s1_train.py", "--config_file", str(s1_cfg_path.resolve())],
        env,
    )

    # Copy final exported weights into speaker folder
    s2_matches = sorted((GSV_ROOT / "SoVITS_weights_v2").glob(f"{exp_name}*.pth"))
    s1_matches = sorted((GSV_ROOT / "GPT_weights_v2").glob(f"{exp_name}*.ckpt"))
    if not s2_matches or not s1_matches:
        raise FileNotFoundError(f"Expected trained weights missing for {exp_name}")

    dst_s2 = weights_dir / f"{spk_id}_sovits.pth"
    dst_s1 = weights_dir / f"{spk_id}_gpt.ckpt"
    shutil.copy2(str(s2_matches[-1]), str(dst_s2))
    shutil.copy2(str(s1_matches[-1]), str(dst_s1))

    idx_path = speakers_dir / "speakers_index.json"
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    info = index["speakers"][spk_id]
    info["trained"] = True
    info["sovits_pth"] = str(dst_s2.resolve())
    info["gpt_ckpt"] = str(dst_s1.resolve())
    idx_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[train] DONE {spk_id} ->\n  GPT:    {dst_s1}\n  SoVITS: {dst_s2}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speakers", nargs="+", required=True, help="Speaker IDs e.g. spk_01 spk_06")
    parser.add_argument("--speakers-dir", type=Path, default=DEFAULT_SPEAKERS_DIR)
    parser.add_argument("--s2-epochs", type=int, default=8)
    parser.add_argument("--s1-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    for spk_id in args.speakers:
        train_speaker(
            spk_id=spk_id,
            speakers_dir=args.speakers_dir,
            s2_epochs=args.s2_epochs,
            s1_epochs=args.s1_epochs,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
