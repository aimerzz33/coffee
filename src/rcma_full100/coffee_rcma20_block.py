# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
# Full license copy: ../../LICENSES/AGPL-3.0.txt
# Modification notice (2026-11): Adapted boundary-aware Residual Cross-Modal
# Attention (RCMA) block from TRP-Net (Zeng et al., Plants 2026) and Ultralytics
# module conventions for isolated P3 feature modulation in DEIM-D-FINE-M.

from __future__ import annotations

import math

import torch
import torch.nn as nn


class RCMA(nn.Module):
    """Boundary-only text-guided residual cross-modal modulation for one visual feature map."""

    accepts_text_feature = True

    def __init__(
        self,
        channels: int,
        text_dim: int = 768,
        attn_dim: int = 64,
        alpha_init: float = 0.001,
        alpha_max: float = 0.02,
    ) -> None:
        """Build the final RCMA-P3-Boundary block with bounded residual strength."""
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if text_dim <= 0:
            raise ValueError(f"text_dim must be positive, got {text_dim}")
        if attn_dim <= 0:
            raise ValueError(f"attn_dim must be positive, got {attn_dim}")
        if not 0.0 < alpha_init <= alpha_max <= 0.02:
            raise ValueError(
                f"alpha_init must be in (0, alpha_max] and alpha_max <= 0.02, got {alpha_init} and {alpha_max}"
            )

        self.channels = int(channels)
        self.text_dim = int(text_dim)
        self.attn_dim = int(attn_dim)
        self.alpha_max = float(alpha_max)

        self.query = nn.Linear(self.text_dim, self.attn_dim)
        self.key = nn.Conv2d(self.channels, self.attn_dim, kernel_size=1, bias=True)
        self.value_pw = nn.Conv2d(self.channels, self.attn_dim, kernel_size=1, bias=True)
        self.value_dw = nn.Conv2d(
            self.attn_dim,
            self.attn_dim,
            kernel_size=3,
            padding=1,
            groups=self.attn_dim,
            bias=True,
        )
        self.edge_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.edge_pw = nn.Conv2d(self.channels, self.attn_dim, kernel_size=1, bias=True)
        self.edge_dw = nn.Conv2d(
            self.attn_dim,
            self.attn_dim,
            kernel_size=3,
            padding=1,
            groups=self.attn_dim,
            bias=True,
        )
        self.value_fuse = nn.Conv2d(self.attn_dim * 2, self.attn_dim, kernel_size=1, bias=True)
        self.delta = nn.Conv2d(self.attn_dim, self.channels, kernel_size=1, bias=True)

        ratio = float(alpha_init) / self.alpha_max
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(ratio / (1.0 - ratio)), dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        """Bound residual strength to (0, alpha_max)."""
        return self.alpha_max * self.alpha_logit.sigmoid()

    def _check_text_feature(self, x: torch.Tensor, text_feature: torch.Tensor) -> torch.Tensor:
        """Validate and move text features to the projection dtype."""
        if text_feature.ndim != 2:
            raise ValueError(f"text_feature must have shape [B, {self.text_dim}], got {tuple(text_feature.shape)}")
        if text_feature.shape[0] != x.shape[0]:
            raise ValueError(f"text_feature batch {text_feature.shape[0]} does not match visual batch {x.shape[0]}")
        return text_feature.to(device=x.device, dtype=self.query.weight.dtype)

    def forward(self, x: torch.Tensor, text_feature: torch.Tensor | None = None) -> torch.Tensor:
        """Return boundary-aware text-modulated features, or identity when text is unavailable."""
        if text_feature is None:
            return x

        text_feature = self._check_text_feature(x, text_feature)
        query = self.query(text_feature).view(x.shape[0], self.attn_dim, 1, 1)
        key = self.key(x)
        base_value = self.value_dw(self.value_pw(x))
        edge = x - self.edge_pool(x)
        edge_value = self.edge_dw(self.edge_pw(edge))
        value = self.value_fuse(torch.cat((base_value, edge_value), dim=1))
        attention = torch.sigmoid((query.to(dtype=key.dtype) * key) / math.sqrt(self.attn_dim))
        delta = self.delta(attention * value)
        alpha = self.alpha.to(device=x.device, dtype=x.dtype)
        return x + alpha * delta.to(dtype=x.dtype)

