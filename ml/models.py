"""Neural E2E policy models.

Every policy consumes a causal context window ``[B, L, F]`` and returns a
single decision vector ``[B, 4]`` for the *last* timestep of the window:

    (logit_long, logit_short, er_long, er_short)

``er_*`` are raw expected net-R predictions (not sigmoided); the win heads are
raw logits consumed by ``BCEWithLogitsLoss``.

Causality contract
------------------
``MLPPolicy`` has no temporal mixing (it reads only the last bar).  ``TCNPolicy``
uses strictly causal dilated convolutions with left-only padding so that the
representation at time ``t`` depends only on inputs ``<= t``.  ``TransformerPolicy``
applies an upper-triangular causal mask.  No future information may leak into a
decision at ``t``.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import E2EConfig

__all__ = [
    "DualHead",
    "MLPPolicy",
    "TCNPolicy",
    "TransformerPolicy",
    "CausalConv1d",
    "CausalConvBlock",
    "build_model",
    "count_parameters",
    "predict_windows",
    "seed_all",
]


def seed_all(seed: int) -> None:
    """Deterministically seed every stochastic source the trainer touches."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DualHead(nn.Module):
    """Two 2-unit heads: win logits ``[long, short]`` and net-R ``[long, short]``."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.logit_head = nn.Linear(in_features, 2)
        self.er_head = nn.Linear(in_features, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.logit_head(x)          # [B, 2]  (long, short)
        er = self.er_head(x)                 # [B, 2]  (long, short)
        return torch.cat([logits, er], dim=-1)  # [B, 4]


class MLPPolicy(nn.Module):
    """Pointwise MLP: reads only the last bar of the context window."""

    def __init__(self, feature_dim: int, hidden: int, layers: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden = hidden
        self.layers = layers
        blocks: list[nn.Module] = []
        in_dim = feature_dim
        for _ in range(layers):
            blocks.append(nn.Linear(in_dim, hidden))
            blocks.append(nn.GELU())
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            in_dim = hidden
        self.backbone = nn.Sequential(*blocks)
        self.head = DualHead(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x[:, -1, :]                      # [B, F] — last timestep only
        return self.head(self.backbone(z))   # [B, 4]


class CausalConv1d(nn.Module):
    """Strictly causal 1-D convolution: left-pad by ``(kernel_size - 1) * dilation``."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, dilation=dilation, padding=0, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        x = F.pad(x, (self.padding, 0))       # left pad only -> output length == input length
        return self.conv(x)


class CausalConvBlock(nn.Module):
    """Residual causal block: conv -> GELU -> dropout -> conv -> residual."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x
        x = self.act(self.conv1(x))
        x = self.drop(x)
        x = self.conv2(x)
        return self.act(x + r)


class TCNPolicy(nn.Module):
    """Temporal convolution network with strictly causal dilated convolutions.

    Dilation doubles per layer (``2**i``); left-only padding keeps the sequence
    length constant so the receptive field grows without any future leakage.
    """

    def __init__(self, feature_dim: int, hidden: int, layers: int, kernel_size: int = 3,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden = hidden
        self.layers = layers
        self.kernel_size = kernel_size
        self.input_proj = nn.Linear(feature_dim, hidden)
        self.norm_in = nn.LayerNorm(hidden)
        self.blocks = nn.ModuleList(
            CausalConvBlock(hidden, kernel_size, 2 ** i, dropout) for i in range(layers)
        )
        self.norm_out = nn.LayerNorm(hidden)
        self.head = DualHead(hidden)

    def sequence_features(self, x: torch.Tensor) -> torch.Tensor:
        """Per-timestep causal features ``[B, L, hidden]`` (used by causality tests)."""
        h = self.input_proj(x)               # [B, L, H]
        h = self.norm_in(h)
        h = h.transpose(1, 2)                # [B, H, L]
        for block in self.blocks:
            h = block(h)
        h = h.transpose(1, 2)                # [B, L, H]
        return self.norm_out(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.sequence_features(x)
        return self.head(h[:, -1, :])        # [B, 4]


class TransformerPolicy(nn.Module):
    """Optional causal transformer policy (upper-triangular attention mask)."""

    def __init__(self, feature_dim: int, hidden: int, layers: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden = hidden
        self.layers = layers
        self.nhead = self._pick_nhead(hidden)
        self.input_proj = nn.Linear(feature_dim, hidden)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=self.nhead,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.head = DualHead(hidden)

    @staticmethod
    def _pick_nhead(hidden: int) -> int:
        for n in (8, 4, 2, 1):
            if hidden % n == 0:
                return n
        return 1

    def sequence_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)               # [B, L, H]
        length = x.shape[1]
        mask = torch.triu(torch.ones(length, length, device=x.device, dtype=torch.bool), diagonal=1)
        return self.encoder(h, mask=mask)    # [B, L, H]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.sequence_features(x)
        return self.head(h[:, -1, :])        # [B, 4]


def build_model(cfg: E2EConfig, feature_dim: int | None = None) -> nn.Module:
    """Build a policy from ``cfg``.

    ``feature_dim`` defaults to ``cfg.extra["feature_dim"]`` and then to
    ``ml.features.FEATURE_NAMES`` so that ``build_model(cfg)`` works once the
    data layer exists.  Synthetic callers pass ``feature_dim`` explicitly.
    """
    if feature_dim is None:
        feature_dim = cfg.extra.get("feature_dim")
    if feature_dim is None:
        try:
            from .features import FEATURE_NAMES

            feature_dim = len(FEATURE_NAMES)
        except Exception as exc:  # pragma: no cover - depends on sibling module
            raise ValueError(
                "feature_dim is unknown: pass feature_dim explicitly or provide "
                "ml.features.FEATURE_NAMES"
            ) from exc
    feature_dim = int(feature_dim)
    if feature_dim < 1:
        raise ValueError("feature_dim must be positive")

    if cfg.arch == "mlp":
        model = MLPPolicy(feature_dim, cfg.hidden, cfg.layers, cfg.dropout)
    elif cfg.arch == "tcn":
        model = TCNPolicy(feature_dim, cfg.hidden, cfg.layers, cfg.kernel_size, cfg.dropout)
    elif cfg.arch == "transformer":
        model = TransformerPolicy(feature_dim, cfg.hidden, cfg.layers, cfg.dropout)
    else:
        raise ValueError(f"unknown arch: {cfg.arch}")

    model.context_len = cfg.context_len
    model.feature_dim = feature_dim
    return model


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def predict_windows(
    model: nn.Module,
    panel,
    indices,
    context_len: int | None = None,
    device: str = "cpu",
    batch_size: int = 256,
) -> np.ndarray:
    """Predict for causal windows gathered from ``panel.X``.

    Two index forms are accepted:

    * ``[N, 2]`` of ``(bar_i, symbol_idx)`` pairs -> ``[N, 4]``; the output
      rows follow the input order exactly.
    * ``[N]`` of bare bar indices -> every symbol at each bar -> ``[N, S, 4]``.

    Output columns are ``(logit_long, logit_short, er_long, er_short)``.
    Windows are gathered causally with zero-padding at the sequence start.
    Runs in ``torch.no_grad`` + eval mode; deterministic for a fixed model.
    """
    from .dataset import gather_windows

    if context_len is None:
        context_len = int(getattr(model, "context_len", 64))

    arr = np.asarray(indices, dtype=np.int64)
    if arr.ndim == 1:
        bars = arr.reshape(-1)
        n_bars = len(bars)
        n_symbols = int(np.asarray(panel.X).shape[1])
        pairs = np.stack(
            [np.repeat(bars, n_symbols), np.tile(np.arange(n_symbols), n_bars)], axis=1
        )
        pred = _predict_pairs(model, panel, pairs, context_len, device, batch_size)
        return pred.reshape(n_bars, n_symbols, 4)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return _predict_pairs(model, panel, arr, context_len, device, batch_size)
    raise ValueError(
        f"indices must be [N, 2] (bar, symbol) pairs or [N] bar indices, got shape {arr.shape}"
    )


def _predict_pairs(
    model: nn.Module,
    panel,
    pairs: np.ndarray,
    context_len: int,
    device: str,
    batch_size: int,
) -> np.ndarray:
    from .dataset import gather_windows

    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    windows = gather_windows(panel.X, pairs, context_len)  # [N, L, F]
    model.eval()
    model.to(device)
    out: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            x = torch.from_numpy(windows[start:start + batch_size]).to(device)
            y = model(x)
            out.append(y.detach().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)
