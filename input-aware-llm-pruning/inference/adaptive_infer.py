"""
Stage 4: Adaptive inference.

For a given input x:
  1. Encode x → feature vector  (frozen base model, mean-pool)
  2. Router predicts s*(x)       (trained FF classifier)
  3. Select the pruned model at sparsity s*(x)
  4. Generate output

All pruned models are loaded lazily and kept in a model cache to avoid
reloading between calls when running in server/batch mode.

Usage (interactive):
    python -m inference.adaptive_infer --config configs/default.yaml

Usage (batch):
    python -m inference.adaptive_infer --config configs/default.yaml \
        --input_file prompts.txt --output_file results.jsonl
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from router.encoder import InputEncoder
from router.model import SparsityRouter, build_router


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Router loading
# ---------------------------------------------------------------------------

def load_router(router_dir: Path, device: str) -> tuple[SparsityRouter, dict]:
    meta_path = router_dir / "router_meta.json"
    ckpt_path = router_dir / "router_best.pt"
    if not meta_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(
            f"Router not found at {router_dir}. Run router.train first."
        )
    with open(meta_path) as f:
        meta = json.load(f)

    model = SparsityRouter(
        input_dim=meta["input_dim"],
        hidden_dims=meta["hidden_dims"],
        n_classes=meta["n_classes"],
        dropout=0.0,  # no dropout at inference
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model, meta


# ---------------------------------------------------------------------------
# Pruned model cache
# ---------------------------------------------------------------------------

class ModelCache:
    """Lazy-loads and caches pruned models keyed by sparsity level."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._cache: dict[float, tuple] = {}

    def get(self, sparsity: float) -> tuple:
        if sparsity not in self._cache:
            self._cache[sparsity] = self._load(sparsity)
        return self._cache[sparsity]

    def _load(self, sparsity: float) -> tuple:
        cfg = self.cfg
        ratio_str = str(sparsity).replace(".", "p")
        pruned_dir = Path(cfg["paths"]["pruned_models_dir"]) / f"sparsity_{ratio_str}"
        device = cfg["inference"]["device"]
        base_model = cfg["model"]["base_model"]
        cache_dir = cfg["model"].get("cache_dir")

        print(f"[ModelCache] Loading model for sparsity={sparsity}...")

        if sparsity == 0.0:
            model = AutoModelForCausalLM.from_pretrained(
                base_model, torch_dtype=torch.float16, cache_dir=cache_dir
            )
            tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)
        else:
            ckpt = pruned_dir / "pruned_model" / "pytorch_model.bin"
            if not ckpt.exists():
                candidates = list(pruned_dir.rglob("pytorch_model.bin"))
                if not candidates:
                    raise FileNotFoundError(f"No checkpoint for sparsity={sparsity} at {pruned_dir}")
                ckpt = candidates[0]

            saved = torch.load(ckpt, map_location="cpu")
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


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    cfg: dict,
) -> str:
    i_cfg = cfg["inference"]
    device = i_cfg["device"]
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=i_cfg["max_new_tokens"],
            temperature=i_cfg["temperature"],
            top_p=i_cfg["top_p"],
            top_k=i_cfg["top_k"],
            do_sample=i_cfg["temperature"] > 0,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Adaptive inference pipeline
# ---------------------------------------------------------------------------

class AdaptiveInferencePipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        router_dir = Path(cfg["paths"]["router_dir"])
        r_device = cfg["router"]["device"]

        print("Loading router...")
        self.router, self.router_meta = load_router(router_dir, r_device)
        self.sparsity_levels: list[float] = self.router_meta["sparsity_levels"]

        print("Loading input encoder...")
        self.encoder = InputEncoder(
            cfg["model"]["base_model"],
            mode=self.router_meta["feature_extractor"],
            device=r_device,
            cache_dir=cfg["model"].get("cache_dir"),
        )

        self.model_cache = ModelCache(cfg)
        self.r_device = r_device

    def __call__(self, prompt: str, verbose: bool = True) -> dict:
        t0 = time.perf_counter()

        # Step 1: encode
        feats = self.encoder.encode([prompt], max_length=self.cfg["labeling"]["max_seq_len"])
        feats_t = torch.from_numpy(feats).float().to(self.r_device)

        # Step 2: route
        with torch.no_grad():
            logits = self.router(feats_t)
            pred_idx = logits.argmax(dim=-1).item()
        sparsity = self.sparsity_levels[pred_idx]

        if verbose:
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
            print(f"[Router] predicted sparsity={sparsity}  probs={[f'{p:.3f}' for p in probs]}")

        # Step 3: generate
        model, tokenizer = self.model_cache.get(sparsity)
        output = generate(model, tokenizer, prompt, self.cfg)

        elapsed = time.perf_counter() - t0
        return {
            "prompt": prompt,
            "output": output,
            "sparsity": sparsity,
            "latency_s": elapsed,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input_file", default=None,
                        help="File with one prompt per line (batch mode)")
    parser.add_argument("--output_file", default=None,
                        help="JSONL output file for batch mode")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipeline = AdaptiveInferencePipeline(cfg)

    if args.input_file:
        prompts = Path(args.input_file).read_text().strip().splitlines()
        out_path = Path(args.output_file) if args.output_file else Path("results.jsonl")
        with open(out_path, "w") as f:
            for i, prompt in enumerate(prompts):
                print(f"\n[{i+1}/{len(prompts)}] {prompt[:80]}...")
                result = pipeline(prompt, verbose=True)
                f.write(json.dumps(result) + "\n")
                print(f"  → sparsity={result['sparsity']}  latency={result['latency_s']:.2f}s")
                print(f"  Output: {result['output'][:200]}")
        print(f"\nSaved {len(prompts)} results to {out_path}")
    else:
        # Interactive mode
        print("\nAdaptive inference ready. Type a prompt (Ctrl+C to quit).\n")
        while True:
            try:
                prompt = input("Prompt: ").strip()
                if not prompt:
                    continue
                result = pipeline(prompt)
                print(f"Sparsity: {result['sparsity']}  ({result['latency_s']:.2f}s)")
                print(f"Output:\n{result['output']}\n")
            except KeyboardInterrupt:
                print("\nBye.")
                break


if __name__ == "__main__":
    main()
