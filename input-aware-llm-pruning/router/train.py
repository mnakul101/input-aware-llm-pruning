"""
Stage 3: Train the sparsity router.

Given pre-computed (features, labels) pairs where labels are s*(x) class indices,
trains a small FF classifier to predict s*(x) for unseen inputs.

Usage:
    python -m router.train --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from router.dataset import load_router_dataset, split_dataset
from router.model import build_router, SparsityRouter


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def train_epoch(
    model: SparsityRouter,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for feats, labels in loader:
        feats, labels = feats.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(feats)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += len(labels)

    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(
    model: SparsityRouter,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for feats, labels in loader:
        feats, labels = feats.to(device), labels.to(device)
        logits = model(feats)
        loss = criterion(logits, labels)
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


def train(cfg: dict) -> None:
    r_cfg = cfg["router"]
    device = r_cfg["device"]
    out_dir = Path(cfg["paths"]["router_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(r_cfg["seed"])
    np.random.seed(r_cfg["seed"])

    dataset, sparsity_levels = load_router_dataset(cfg)
    train_set, val_set = split_dataset(dataset, r_cfg["val_split"], r_cfg["seed"])

    train_loader = DataLoader(train_set, batch_size=r_cfg["batch_size"], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=r_cfg["batch_size"] * 2, shuffle=False, num_workers=2)

    input_dim = dataset.features.shape[1]
    n_classes = len(sparsity_levels)
    model = build_router(cfg, input_dim, n_classes).to(device)
    print(f"\nRouter: input_dim={input_dim}, n_classes={n_classes}")
    print(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=r_cfg["lr"], weight_decay=r_cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=r_cfg["epochs"])
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    history = []

    print(f"\nTraining for {r_cfg['epochs']} epochs...")
    for epoch in range(1, r_cfg["epochs"] + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(row)
        print(
            f"Epoch {epoch:3d}/{r_cfg['epochs']}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), out_dir / "router_best.pt")

    torch.save(model.state_dict(), out_dir / "router_last.pt")
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Save metadata needed at inference time
    meta = {
        "input_dim": input_dim,
        "n_classes": n_classes,
        "hidden_dims": r_cfg["hidden_dims"],
        "dropout": r_cfg["dropout"],
        "sparsity_levels": sparsity_levels,
        "best_val_acc": best_val_acc,
        "feature_extractor": r_cfg["feature_extractor"],
    }
    with open(out_dir / "router_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nBest val acc: {best_val_acc:.4f}")
    print(f"Checkpoints saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
