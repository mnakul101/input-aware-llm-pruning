"""
LoRA post-training wrapper for each pruned model.

Calls LLM-Pruner's post_training.py as a subprocess, pointing it at each
pruned checkpoint produced by run_pruner.py.

Usage:
    python -m pruning.post_train --config configs/default.yaml --sparsity 0.5
    python -m pruning.post_train --config configs/default.yaml --all
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from pruning.run_pruner import load_config, pruned_model_path


def post_trained_path(cfg: dict, sparsity: float) -> Path:
    ratio_str = str(sparsity).replace(".", "p")
    return Path(cfg["paths"]["post_trained_dir"]) / f"sparsity_{ratio_str}"


def find_pruned_checkpoint(pruned_dir: Path) -> Path:
    """Locate the pytorch_model.bin produced by hf_prune.py."""
    # hf_prune.py saves to <save_ckpt_log_name>/pytorch_model.bin
    candidates = list(pruned_dir.rglob("pytorch_model.bin"))
    if not candidates:
        raise FileNotFoundError(
            f"No pytorch_model.bin found under {pruned_dir}. "
            "Run pruning.run_pruner first."
        )
    return candidates[0]


def run_post_train(cfg: dict, sparsity: float) -> Path:
    out_dir = post_trained_path(cfg, sparsity)
    out_dir.mkdir(parents=True, exist_ok=True)

    if sparsity == 0.0:
        # Dense model: post-training is optional but supported.
        # Point directly at the base model instead of a pruned checkpoint.
        pruned_ckpt = None
    else:
        pruned_dir = pruned_model_path(cfg, sparsity)
        pruned_ckpt = find_pruned_checkpoint(pruned_dir)

    llm_pruner_dir = Path(cfg["paths"]["llm_pruner_dir"])
    script = llm_pruner_dir / "post_training.py"
    if not script.exists():
        raise FileNotFoundError(
            f"post_training.py not found at {script}. "
            "Run setup.sh to clone LLM-Pruner first."
        )

    pt_cfg = cfg["post_training"]
    cmd = [
        sys.executable, str(script),
        "--data_path", pt_cfg["data_path"],
        "--output_dir", str(out_dir),
        "--lora_r", str(pt_cfg["lora_r"]),
        "--lora_alpha", str(pt_cfg["lora_alpha"]),
        "--lora_dropout", str(pt_cfg["lora_dropout"]),
        "--lora_target_modules", pt_cfg["lora_target_modules"],
        "--num_epochs", str(pt_cfg["num_epochs"]),
        "--learning_rate", str(pt_cfg["learning_rate"]),
        "--batch_size", str(pt_cfg["batch_size"]),
        "--micro_batch_size", str(pt_cfg["micro_batch_size"]),
        "--cutoff_len", str(pt_cfg["cutoff_len"]),
    ]

    if pruned_ckpt is not None:
        cmd += ["--prune_model", str(pruned_ckpt)]
    else:
        cmd += ["--base_model", cfg["model"]["base_model"]]

    if cfg["model"].get("cache_dir"):
        cmd += ["--cache_dir", cfg["model"]["cache_dir"]]

    print(f"\n[Post-training] sparsity={sparsity}")
    print("CMD:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(llm_pruner_dir), check=True)
    return out_dir


def run_all(cfg: dict) -> None:
    if not cfg["post_training"].get("enabled", True):
        print("Post-training disabled in config, skipping.")
        return
    for s in cfg["sparsity"]["levels"]:
        run_post_train(cfg, s)
    print(f"\nAll post-trained adapters saved under {cfg['paths']['post_trained_dir']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sparsity", type=float, default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.all:
        run_all(cfg)
    elif args.sparsity is not None:
        run_post_train(cfg, args.sparsity)
    else:
        parser.error("Provide --sparsity <float> or --all")


if __name__ == "__main__":
    main()
