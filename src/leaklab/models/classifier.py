"""The classifier: a small CNN that is deliberately differential-privacy friendly.

This is the model every part of LeakLab trains: the careless baseline, the
DP-trained versions, the shadow models for the attack, and the train-on-synthetic
classifier. There is one design choice worth stating because it trips people up the
first time: it uses GroupNorm, not BatchNorm.

BatchNorm normalises each activation using statistics computed *across the other
examples in the batch*. That mixing is exactly what differentially private training
forbids, because DP needs each example's contribution to be isolated so it can be
clipped and accounted for on its own. GroupNorm normalises within a single example's
own channels, so it leaves the per-example gradients clean. Swapping the two is the
standard fix, and it is the reason a DP CNN does not just reuse a textbook BatchNorm
CNN.

The network is intentionally tiny (two conv blocks and a small head) so that the
whole project, including dozens of shadow models, runs on a laptop. It is large
enough to learn the task and, on a small training set, large enough to overfit and
memorise individual examples, which is precisely the behaviour the privacy attacks
are meant to catch.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """A compact 28x28 grayscale classifier. GroupNorm throughout, no BatchNorm."""

    def __init__(self, n_classes: int = 2, width: int = 16, dropout: float = 0.0, in_channels: int = 1):
        super().__init__()
        # GroupNorm with a few groups; for tiny widths we fall back to 1 group
        # (which is LayerNorm-like) so the channel count never has to be divisible
        # by a fixed group number.
        def gn(c: int) -> nn.GroupNorm:
            groups = 1 if c < 4 else 4
            return nn.GroupNorm(groups, c)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, padding=1),
            gn(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                       # 28 -> 14
            nn.Conv2d(width, width * 2, kernel_size=3, padding=1),
            gn(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                       # 14 -> 7
        )
        # A flatten head (rather than global average pooling) keeps the 7x7 spatial
        # detail, which gives the model enough capacity to overfit a small training
        # set. That is deliberate: a model that cannot memorise has nothing for a
        # membership inference attack to find, and the whole project is about finding
        # exactly that.
        feat_dim = (width * 2) * 7 * 7
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))         # (B, n_classes) logits


def build_classifier(n_classes: int = 2, width: int = 16, dropout: float = 0.0, in_channels: int = 1) -> SmallCNN:
    """Factory, so callers never import the class directly and configs stay in one place."""
    return SmallCNN(n_classes=n_classes, width=width, dropout=dropout, in_channels=in_channels)


def count_parameters(model: nn.Module) -> int:
    """Trainable parameter count, handy for the README and sanity checks."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
