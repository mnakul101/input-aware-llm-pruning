"""
Input feature extractor for the router.

Encodes a raw text input x into a fixed-size feature vector by:
  1. Tokenizing x with the base model tokenizer.
  2. Running a forward pass through the frozen embedding layer (fast) or
     the frozen full model (richer but slower), depending on config.
  3. Mean-pooling over the sequence dimension.

Features are cached to disk so they only need to be computed once.

Usage:
    python -m router.encoder --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


class InputEncoder(nn.Module):
    """
    Wraps a frozen LLM to produce mean-pooled hidden-state features.

    Two modes:
      - 'embedding_mean_pool': uses only the token embedding matrix —
        very fast, no transformer layers involved.
      - 'last_hidden_mean_pool': runs a full forward pass and pools the
        final hidden state — richer but 5-10× slower.
    """

    def __init__(
        self,
        base_model_name: str,
        mode: str = "embedding_mean_pool",
        device: str = "cuda",
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.mode = mode
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name, cache_dir=cache_dir)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"[Encoder] Loading base model for feature extraction: {base_model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16,
            cache_dir=cache_dir,
        )
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Feature dimensionality
        self.feature_dim = self.model.config.hidden_size

    @torch.no_grad()
    def encode(self, texts: list[str], max_length: int = 256, batch_size: int = 16) -> np.ndarray:
        """Return float32 features of shape (N, feature_dim)."""
        all_feats = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            if self.mode == "embedding_mean_pool":
                embeds = self.model.get_input_embeddings()(input_ids)  # (B, T, D)
                mask = attention_mask.unsqueeze(-1).float()
                feats = (embeds * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            elif self.mode == "last_hidden_mean_pool":
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                hidden = out.hidden_states[-1]  # (B, T, D)
                mask = attention_mask.unsqueeze(-1).float()
                feats = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                raise ValueError(f"Unknown encoder mode: {self.mode}")

            all_feats.append(feats.cpu().float().numpy())

        return np.concatenate(all_feats, axis=0)  # (N, D)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    cfg = load_config(args.config)
    r_cfg = cfg["router"]
    labels_dir = Path(cfg["paths"]["labels_dir"])
    features_dir = Path(cfg["paths"]["features_dir"])
    features_dir.mkdir(parents=True, exist_ok=True)

    texts_path = labels_dir / "texts.json"
    if not texts_path.exists():
        raise FileNotFoundError(
            "texts.json not found. Run labeling.compute_scores first."
        )
    with open(texts_path) as f:
        texts = json.load(f)

    max_length = args.max_length or cfg["labeling"]["max_seq_len"]

    encoder = InputEncoder(
        cfg["model"]["base_model"],
        mode=r_cfg["feature_extractor"],
        device=r_cfg["device"],
        cache_dir=cfg["model"].get("cache_dir"),
    )

    print(f"Encoding {len(texts)} texts (mode={r_cfg['feature_extractor']})...")
    features = encoder.encode(texts, max_length=max_length, batch_size=args.batch_size)

    np.save(features_dir / "features.npy", features)
    np.save(features_dir / "feature_dim.npy", np.array([features.shape[1]]))
    print(f"Features saved: {features_dir}/features.npy  shape={features.shape}")


if __name__ == "__main__":
    main()
