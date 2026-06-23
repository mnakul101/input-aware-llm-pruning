"""
Stage 2a: Compute p(y|x, s) for every (input, sparsity) pair.

For each input x in the calibration dataset and each sparsity level s, we
compute the negative perplexity of the pruned model on x:

    score(x, s) = -PPL(x; model_s)   [higher = better quality]

Results are saved as a numpy array of shape (N, |S|) alongside the raw texts.

Usage:
    python -m labeling.compute_scores --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(
    base_model: str,
    pruned_ckpt: Optional[Path],
    device: str,
    cache_dir: Optional[str],
):
    """Load a (possibly pruned) causal LM."""
    if pruned_ckpt is not None and (pruned_ckpt / "pytorch_model.bin").exists():
        model = torch.load(pruned_ckpt / "pytorch_model.bin", map_location="cpu")
        # LLM-Pruner saves {'model': ..., 'tokenizer': ...} in the bin
        if isinstance(model, dict) and "model" in model:
            tokenizer = model.get("tokenizer")
            model = model["model"]
        else:
            tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            cache_dir=cache_dir,
        )
        tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)

    model = model.to(device).eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def compute_perplexity_batch(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    max_seq_len: int,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Return per-sample negative log-perplexity (i.e. log-likelihood) for each text."""
    ppls = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            # out.loss is mean cross-entropy over the whole batch; we want per-sample
            # Re-compute per sample for finer granularity
            logits = out.logits  # (B, T, V)
            shift_logits = logits[:, :-1].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous().float()

            loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
            token_losses = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ).view(input_ids.size(0), -1)  # (B, T-1)

            # Average over non-padding tokens
            sample_loss = (token_losses * shift_mask).sum(dim=1) / shift_mask.sum(dim=1).clamp(min=1)
            sample_ppl = sample_loss.exp()
            ppls.append(sample_ppl.cpu().float().numpy())

    return np.concatenate(ppls, axis=0)  # (N,)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_calibration_texts(dataset_name: str, n_samples: int, seed: int = 42) -> list[str]:
    if dataset_name == "wikitext2":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        texts = [t for t in ds["text"] if len(t.strip()) > 50]
    elif dataset_name == "ptb":
        ds = load_dataset("ptb_text_only", "penn_treebank", split="train")
        texts = ds["sentence"]
    elif dataset_name == "c4":
        ds = load_dataset("c4", "en", split="train", streaming=True)
        texts = [row["text"] for row in ds.take(n_samples * 2) if len(row["text"].strip()) > 50]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(texts), size=min(n_samples, len(texts)), replace=False)
    return [texts[i] for i in idx]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def get_pruned_ckpt(cfg: dict, sparsity: float) -> Optional[Path]:
    if sparsity == 0.0:
        return None
    ratio_str = str(sparsity).replace(".", "p")
    return Path(cfg["paths"]["pruned_models_dir"]) / f"sparsity_{ratio_str}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    l_cfg = cfg["labeling"]
    out_dir = Path(cfg["paths"]["labels_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {l_cfg['n_samples']} calibration texts from {l_cfg['dataset']}...")
    texts = load_calibration_texts(l_cfg["dataset"], l_cfg["n_samples"], seed=args.seed)

    # Save texts so assign_labels.py can pair them up
    with open(out_dir / "texts.json", "w") as f:
        json.dump(texts, f)
    print(f"Saved {len(texts)} texts to {out_dir}/texts.json")

    sparsity_levels = cfg["sparsity"]["levels"]
    scores = np.zeros((len(texts), len(sparsity_levels)), dtype=np.float32)

    for j, sparsity in enumerate(sparsity_levels):
        print(f"\n--- Computing scores for sparsity={sparsity} ---")
        pruned_ckpt = get_pruned_ckpt(cfg, sparsity)

        model, tokenizer = load_model_and_tokenizer(
            cfg["model"]["base_model"],
            pruned_ckpt,
            l_cfg["device"],
            cfg["model"].get("cache_dir"),
        )

        ppl = compute_perplexity_batch(
            model, tokenizer, texts,
            l_cfg["max_seq_len"], l_cfg["batch_size"], l_cfg["device"],
        )
        scores[:, j] = -ppl  # negative PPL = higher is better

        # Free VRAM before loading next model
        del model
        torch.cuda.empty_cache()

        print(f"  sparsity={sparsity}: mean PPL={(-scores[:, j]).mean():.2f}")

    np.save(out_dir / "scores.npy", scores)
    np.save(out_dir / "sparsity_levels.npy", np.array(sparsity_levels))
    print(f"\nScores saved to {out_dir}/scores.npy  shape={scores.shape}")


if __name__ == "__main__":
    main()
