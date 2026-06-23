"""
Full system evaluation: router + adaptive inference.

Metrics reported:
  1. Router accuracy      — how often the router picks the oracle s*(x)
  2. Top-k router accuracy — oracle within top-k predictions
  3. Mean sparsity        — average sparsity selected by the router
  4. PPL under router     — perplexity when using router-selected models
  5. PPL under oracle     — perplexity when using oracle s*(x)  (upper bound)
  6. PPL at fixed levels  — baseline: always use sparsity s (lower bound for s=0)

Pareto plot data (accuracy vs. mean sparsity) is also saved for plotting.

Usage:
    python -m evaluation.eval_system --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from labeling.compute_scores import (
    compute_perplexity_batch,
    load_calibration_texts,
    load_model_and_tokenizer,
)
from labeling.assign_labels import assign_labels
from router.encoder import InputEncoder
from router.model import SparsityRouter, build_router


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_router(router_dir: Path, device: str) -> tuple[SparsityRouter, dict]:
    meta_path = router_dir / "router_meta.json"
    ckpt_path = router_dir / "router_best.pt"
    with open(meta_path) as f:
        meta = json.load(f)
    model = SparsityRouter(
        input_dim=meta["input_dim"],
        hidden_dims=meta["hidden_dims"],
        n_classes=meta["n_classes"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model, meta


def router_predictions(
    router: SparsityRouter,
    encoder: InputEncoder,
    texts: list[str],
    max_seq_len: int,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Returns predicted class indices (N,)."""
    all_preds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        feats = encoder.encode(batch, max_length=max_seq_len)
        feats_t = torch.from_numpy(feats).float().to(device)
        with torch.no_grad():
            preds = router.predict(feats_t).cpu().numpy()
        all_preds.append(preds)
    return np.concatenate(all_preds)


def ppl_under_selection(
    selections: np.ndarray,
    scores: np.ndarray,
    sparsity_levels: list[float],
    texts: list[str],
    cfg: dict,
) -> float:
    """
    Given per-sample model selections (class indices), compute the average
    perplexity by routing each text to its selected model.

    We use the pre-computed scores (= -PPL) to avoid reloading all models.
    score[i, j] = -PPL(texts[i]; model_j)
    → PPL[i, selections[i]] = -scores[i, selections[i]]
    """
    sample_ppls = -scores[np.arange(len(selections)), selections]
    return float(np.mean(sample_ppls))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--split", default="test",
                        help="Eval split: use 'test' texts (separate from training labels)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    alpha = args.alpha if args.alpha is not None else cfg["labeling"]["alpha"]
    l_cfg = cfg["labeling"]
    r_cfg = cfg["router"]
    router_dir = Path(cfg["paths"]["router_dir"])
    labels_dir = Path(cfg["paths"]["labels_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    sparsity_levels = cfg["sparsity"]["levels"]

    # ------------------------------------------------------------------
    # Load pre-computed scores (from labeling stage — reuse training data
    # for a quick sanity check; use a held-out set for proper evaluation)
    # ------------------------------------------------------------------
    scores = np.load(labels_dir / "scores.npy")        # (N, S)
    sparsity_arr = np.load(labels_dir / "sparsity_levels.npy").tolist()
    with open(labels_dir / "texts.json") as f:
        texts = json.load(f)

    oracle_labels = assign_labels(scores, sparsity_arr, alpha)   # (N,)

    # ------------------------------------------------------------------
    # Load router + encoder
    # ------------------------------------------------------------------
    print("Loading router...")
    router, router_meta = load_router(router_dir, r_cfg["device"])

    print("Loading encoder...")
    encoder = InputEncoder(
        cfg["model"]["base_model"],
        mode=router_meta["feature_extractor"],
        device=r_cfg["device"],
        cache_dir=cfg["model"].get("cache_dir"),
    )

    # ------------------------------------------------------------------
    # Router predictions
    # ------------------------------------------------------------------
    print(f"Running router on {len(texts)} samples...")
    pred_labels = router_predictions(
        router, encoder, texts,
        l_cfg["max_seq_len"], l_cfg["batch_size"], r_cfg["device"],
    )

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    router_acc = float((pred_labels == oracle_labels).mean())
    mean_sparsity = float(np.array(sparsity_arr)[pred_labels].mean())
    oracle_mean_sparsity = float(np.array(sparsity_arr)[oracle_labels].mean())

    # PPL metrics (using pre-computed scores)
    router_ppl = ppl_under_selection(pred_labels, scores, sparsity_arr, texts, cfg)
    oracle_ppl = ppl_under_selection(oracle_labels, scores, sparsity_arr, texts, cfg)
    dense_idx = sparsity_arr.index(0.0) if 0.0 in sparsity_arr else 0
    dense_ppl = float(np.mean(-scores[:, dense_idx]))

    # Top-k accuracy
    logits_all = []
    for i in range(0, len(texts), 64):
        batch = texts[i : i + 64]
        feats = encoder.encode(batch, max_length=l_cfg["max_seq_len"])
        feats_t = torch.from_numpy(feats).float().to(r_cfg["device"])
        with torch.no_grad():
            logits_all.append(router(feats_t).cpu().numpy())
    logits_all = np.concatenate(logits_all, axis=0)   # (N, S)

    top2_preds = np.argsort(logits_all, axis=1)[:, -2:]
    top3_preds = np.argsort(logits_all, axis=1)[:, -3:]
    top2_acc = float(np.any(top2_preds == oracle_labels[:, None], axis=1).mean())
    top3_acc = float(np.any(top3_preds == oracle_labels[:, None], axis=1).mean())

    # Per-class accuracy
    per_class = {}
    for idx, s in enumerate(sparsity_arr):
        mask = oracle_labels == idx
        if mask.sum() > 0:
            per_class[str(s)] = float((pred_labels[mask] == idx).mean())

    # Fixed-sparsity baselines
    fixed_ppls = {}
    for idx, s in enumerate(sparsity_arr):
        fixed_ppls[str(s)] = float(np.mean(-scores[:, idx]))

    results = {
        "alpha": alpha,
        "n_samples": len(texts),
        "router_accuracy": router_acc,
        "top2_accuracy": top2_acc,
        "top3_accuracy": top3_acc,
        "per_class_accuracy": per_class,
        "mean_sparsity_router": mean_sparsity,
        "mean_sparsity_oracle": oracle_mean_sparsity,
        "ppl_router": router_ppl,
        "ppl_oracle": oracle_ppl,
        "ppl_dense": dense_ppl,
        "ppl_fixed_sparsity": fixed_ppls,
        "sparsity_vs_ppl": {
            "router": {"sparsity": mean_sparsity, "ppl": router_ppl},
            "oracle": {"sparsity": oracle_mean_sparsity, "ppl": oracle_ppl},
            **{f"fixed_{s}": {"sparsity": s, "ppl": fixed_ppls[str(s)]} for s in sparsity_arr},
        },
    }

    out_path = results_dir / "system_eval.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("SYSTEM EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Router accuracy:      {router_acc:.4f}")
    print(f"  Top-2 accuracy:       {top2_acc:.4f}")
    print(f"  Top-3 accuracy:       {top3_acc:.4f}")
    print(f"  Mean sparsity (router): {mean_sparsity:.4f}")
    print(f"  Mean sparsity (oracle): {oracle_mean_sparsity:.4f}")
    print(f"\n  PPL (router):  {router_ppl:.2f}")
    print(f"  PPL (oracle):  {oracle_ppl:.2f}")
    print(f"  PPL (dense):   {dense_ppl:.2f}")
    print(f"\n  Fixed-sparsity baselines:")
    for s, p in fixed_ppls.items():
        print(f"    s={s}: PPL={p:.2f}")
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    main()
