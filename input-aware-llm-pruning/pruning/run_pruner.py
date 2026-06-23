"""
Wrapper around LLM-Pruner's hf_prune.py.

Prunes a base model at a given sparsity ratio and saves the pruned checkpoint.
Calls hf_prune.py as a subprocess so the LLM-Pruner repo can be used unmodified.

Usage:
    python -m pruning.run_pruner --config configs/default.yaml --sparsity 0.5
    python -m pruning.run_pruner --config configs/default.yaml --all
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def pruned_model_path(cfg: dict, sparsity: float) -> Path:
    ratio_str = str(sparsity).replace(".", "p")
    return Path(cfg["paths"]["pruned_models_dir"]) / f"sparsity_{ratio_str}"


def run_pruner(cfg: dict, sparsity: float) -> Path:
    """Run LLM-Pruner's hf_prune.py for a single sparsity level."""
    if sparsity == 0.0:
        # No pruning needed — the dense base model is already the 0.0 checkpoint.
        # We just record its path so downstream code can treat it uniformly.
        out_dir = pruned_model_path(cfg, sparsity)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Write a sentinel so downstream code knows this is the dense model.
        (out_dir / "IS_DENSE_MODEL.txt").write_text(cfg["model"]["base_model"])
        print(f"[sparsity=0.0] No pruning — base model recorded at {out_dir}")
        return out_dir

    out_dir = pruned_model_path(cfg, sparsity)
    out_dir.mkdir(parents=True, exist_ok=True)

    llm_pruner_dir = Path(cfg["paths"]["llm_pruner_dir"])
    script = llm_pruner_dir / "hf_prune.py"
    if not script.exists():
        raise FileNotFoundError(
            f"hf_prune.py not found at {script}. "
            "Run setup.sh to clone LLM-Pruner first."
        )

    p_cfg = cfg["pruning"]
    cmd = [
        sys.executable, str(script),
        "--base_model", cfg["model"]["base_model"],
        "--pruning_ratio", str(sparsity),
        "--pruner_type", p_cfg["pruner_type"],
        "--max_seq_len", str(p_cfg["max_seq_len"]),
        "--device", p_cfg["device"],
        "--eval_device", p_cfg["eval_device"],
        "--save_model",
        "--save_ckpt_log_name", str(out_dir / "pruned_model"),
    ]

    if p_cfg.get("block_wise"):
        cmd += [
            "--block_wise",
            "--block_mlp_layer_start", str(p_cfg["block_mlp_layer_start"]),
            "--block_mlp_layer_end", str(p_cfg["block_mlp_layer_end"]),
            "--block_attention_layer_start", str(p_cfg["block_attention_layer_start"]),
            "--block_attention_layer_end", str(p_cfg["block_attention_layer_end"]),
        ]

    if cfg["model"].get("cache_dir"):
        cmd += ["--cache_dir", cfg["model"]["cache_dir"]]

    print(f"\n[Pruning] sparsity={sparsity}")
    print("CMD:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(llm_pruner_dir), check=True)
    return out_dir


def run_all(cfg: dict) -> None:
    levels = cfg["sparsity"]["levels"]
    for s in levels:
        run_pruner(cfg, s)
    print(f"\nAll pruned models saved under {cfg['paths']['pruned_models_dir']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sparsity", type=float, default=None,
                        help="Single sparsity level to prune at")
    parser.add_argument("--all", action="store_true",
                        help="Prune at all levels defined in config")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.all:
        run_all(cfg)
    elif args.sparsity is not None:
        run_pruner(cfg, args.sparsity)
    else:
        parser.error("Provide --sparsity <float> or --all")


if __name__ == "__main__":
    main()
