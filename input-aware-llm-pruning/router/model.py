"""
Router network: predicts the optimal sparsity class for a given input embedding.

Architecture: small feed-forward classifier
  Input  → Linear → ReLU → Dropout → ... → Linear → logits over sparsity classes

At inference: argmax over logits gives the predicted sparsity index.
"""

import torch
import torch.nn as nn


class SparsityRouter(nn.Module):
    """
    Feed-forward classifier mapping input features → sparsity class.

    Args:
        input_dim:    Dimension of input feature vector (from encoder).
        hidden_dims:  Sequence of hidden layer widths.
        n_classes:    Number of sparsity levels (= len(sparsity_levels)).
        dropout:      Dropout probability between hidden layers.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        n_classes: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, input_dim) → logits: (B, n_classes)"""
        return self.net(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Returns predicted class indices (B,)."""
        with torch.no_grad():
            return self.forward(x).argmax(dim=-1)


def build_router(cfg: dict, input_dim: int, n_classes: int) -> SparsityRouter:
    r_cfg = cfg["router"]
    return SparsityRouter(
        input_dim=input_dim,
        hidden_dims=r_cfg["hidden_dims"],
        n_classes=n_classes,
        dropout=r_cfg["dropout"],
    )
