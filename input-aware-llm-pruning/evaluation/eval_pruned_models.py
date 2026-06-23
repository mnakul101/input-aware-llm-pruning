"""
Evaluate each pruned model independently.

Reports per-sparsity:
  - Perplexity on wikitext2 / ptb test set
  - Parameter count and reduction vs dense
  - Optional: zero-shot accuracy on common benchmarks (if lm-eval is installed)

Usage:
    python -m evaluation.eval_pruned_models --config configs/default.yaml
    python -m evaluation.eval_pruned_models --config configs/default.yaml --dataset ptb
    python -m evaluation.eval_pruned_models --config configs/default.yaml --lm_eval --tasks piqa,hellaswag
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


def load_model_for_eval(cfg: dict, sparsity: float) -> tuple:
    ratio_str = str(sparsity).replace(".", "p")
    pruned_dir = Path(cfg["paths"]["pruned_models_dir"]) / f"sparsity_{ratio_str}"
    device = cfg["labeling"]["device"]
    base_model = cfg["model"]["base_model"]
    cache_dir = cfg["model"].get("cache_dir")

    if sparsity == 0.0:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.float16, cache_dir=cache_dir
        )
        tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)
    else:
        candidates = list(pruned_dir.rglob("pytorch_model.bin"))
        if not candidates:
            raise FileNotFoundError(f"No checkpoint for sparsity={sparsity}")
        saved = torch.load(candidates[0], map_location="cpu")
        if isinstance(saved, dict) and "model" in saved:
            tokenizer = saved.get("tokenizer") or AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)
            model = saved["model"]
        else:
            model = saved
            tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)

    model = model.to(device).eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def compute_ppl(
    model: torch.nn.Module,
    tokenizer,
    dataset_name: str,
    max_seq_len: int,
    device: str,
) -> float:
    if dataset_name == "wikitext2":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
    elif dataset_name == "ptb":
        ds = load_dataset("ptb_text_only", "penn_treebank", split="test")
        text = "\n\n".join(ds["sentence"])
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings["input_ids"].to(device)
    stride = max_seq_len
    seq_len = input_ids.shape[1]

    nlls = []
    prev_end = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_seq_len, seq_len)
        target_len = end - prev_end
        chunk = input_ids[:, begin:end]
        labels = chunk.clone()
        labels[:, :-target_len] = -100  # only score the new tokens

        with torch.no_grad():
            out = model(chunk, labels=labels)
        nlls.append(out.loss * target_len)
        prev_end = end
        if end == seq_len:
            break

    ppl = torch.exp(torch.stack(nlls).sum() / seq_len).item()
    return ppl


def run_lm_eval(model, tokenizer, tasks: list[str], device: str) -> dict:
    """Run lm-evaluation-harness benchmarks (optional)."""
    try:
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM

        lm = HFLM(pretrained=model, tokenizer=tokenizer)
        results = evaluator.simple_evaluate(model=lm, tasks=tasks, num_fewshot=0)
        return {t: results["results"][t] for t in tasks}
    except ImportError:
        print("  [Warning] lm-eval not installed; skipping benchmark tasks.")
        return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default="wikitext2", choices=["wikitext2", "ptb"])
    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--lm_eval", action="store_true", help="Run lm-eval benchmarks")
    parser.add_argument("--tasks", default="piqa,hellaswag,winogrande,arc_easy,arc_challenge",
                        help="Comma-separated lm-eval tasks")
    args = parser.parse_args()

    cfg = load_config(args.config)
    max_seq_len = args.max_seq_len or cfg["labeling"]["max_seq_len"]
    device = cfg["labeling"]["device"]
    tasks = args.tasks.split(",") if args.lm_eval else []

    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    dense_params = None

    print(f"\n{'Sparsity':>10}  {'Params':>12}  {'Reduction':>10}  {'PPL':>8}")
    print("-" * 50)

    for sparsity in cfg["sparsity"]["levels"]:
        try:
            model, tokenizer = load_model_for_eval(cfg, sparsity)
        except FileNotFoundError as e:
            print(f"  sparsity={sparsity}: MISSING ({e})")
            continue

        n_params = count_parameters(model)
        if dense_params is None:
            dense_params = n_params
        reduction = 1.0 - n_params / dense_params

        ppl = compute_ppl(model, tokenizer, args.dataset, max_seq_len, device)

        row = {
            "sparsity": sparsity,
            "n_params": n_params,
            "reduction": reduction,
            "ppl": ppl,
        }

        if tasks:
            bench = run_lm_eval(model, tokenizer, tasks, device)
            row["benchmarks"] = bench

        all_results[str(sparsity)] = row
        print(f"  {sparsity:>10.1f}  {n_params/1e9:>10.2f}B  {reduction:>10.1%}  {ppl:>8.2f}")

        del model
        torch.cuda.empty_cache()

    out_path = results_dir / f"pruned_model_eval_{args.dataset}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
