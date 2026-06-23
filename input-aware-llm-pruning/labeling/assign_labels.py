"""
Stage 2b: Assign optimal sparsity labels using the objective:

    s*(x) = argmax_s  p(y|x, s) + α · s

where p(y|x, s) = score(x, s) = -PPL(x; model_s)  (higher = better quality)
and s is the sparsity ratio (higher = more efficient).

Produces:
  data/labels/labels.npy       — integer class index per sample
  data/labels/label_info.json  — mapping from class index to sparsity value + stats

Usage:
    python -m labeling.assign_labels --config configs/default.yaml
    python -m labeling.assign_labels --config configs/default.yaml --alpha 0.2
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def assign_labels(scores: np.ndarray, sparsity_levels: list[float], alpha: float) -> np.ndarray:
    """
    scores : (N, S) float — score(x, s) = -PPL; higher is better
    returns: (N,) int     — index into sparsity_levels for each sample
    """
    s_arr = np.array(sparsity_levels, dtype=np.float32)  # (S,)
    # Objective: score(x,s) + α·s  for each (sample, sparsity) pair
    objectives = scores + alpha * s_arr[np.newaxis, :]    # (N, S)
    return objectives.argmax(axis=1)                       # (N,)


def print_distribution(labels: np.ndarray, sparsity_levels: list[float]) -> None:
    print("\nLabel distribution:")
    print(f"  {'Sparsity':>10}  {'Count':>8}  {'Fraction':>10}")
    for idx, s in enumerate(sparsity_levels):
        count = (labels == idx).sum()
        frac = count / len(labels)
        print(f"  {s:>10.1f}  {count:>8d}  {frac:>10.3f}")
    mean_s = np.array(sparsity_levels)[labels].mean()
    print(f"\n  Mean achieved sparsity: {mean_s:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Override alpha from config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    alpha = args.alpha if args.alpha is not None else cfg["labeling"]["alpha"]
    labels_dir = Path(cfg["paths"]["labels_dir"])

    scores = np.load(labels_dir / "scores.npy")           # (N, S)
    sparsity_levels = np.load(labels_dir / "sparsity_levels.npy").tolist()

    print(f"Loaded scores: {scores.shape}  sparsity_levels: {sparsity_levels}")
    print(f"alpha = {alpha}")

    labels = assign_labels(scores, sparsity_levels, alpha)

    np.save(labels_dir / "labels.npy", labels)
    print(f"\nLabels saved to {labels_dir}/labels.npy")

    print_distribution(labels, sparsity_levels)

    info = {
        "alpha": alpha,
        "sparsity_levels": sparsity_levels,
        "n_samples": len(labels),
        "class_counts": {str(s): int((labels == i).sum()) for i, s in enumerate(sparsity_levels)},
        "mean_sparsity": float(np.array(sparsity_levels)[labels].mean()),
    }
    with open(labels_dir / "label_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"Metadata saved to {labels_dir}/label_info.json")


if __name__ == "__main__":
    main()
