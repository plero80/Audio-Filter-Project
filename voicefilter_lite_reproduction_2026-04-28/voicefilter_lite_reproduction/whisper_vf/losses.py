"""Losses for Whisper-feature VoiceFilter training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import sequence_mask


@dataclass
class WhisperVFLossConfig:
    alpha: float = 4.0
    feature_weight: float = 1.0
    identity_weight: float = 0.05
    smoothness_weight: float = 0.02
    aux_weight: float = 0.05


class WhisperVFLoss(nn.Module):
    def __init__(self, config: WhisperVFLossConfig = WhisperVFLossConfig()):
        super().__init__()
        self.config = config

    @staticmethod
    def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        while mask.dim() < values.dim():
            mask = mask.unsqueeze(-1)
        mask = mask.to(values.device, values.dtype)
        return (values * mask).sum() / mask.sum().clamp_min(1e-8)

    def forward(
        self,
        noisy: torch.Tensor,
        clean: torch.Tensor,
        enhanced: torch.Tensor,
        control: torch.Tensor,
        lengths: torch.Tensor,
        overlap_pred: Optional[torch.Tensor] = None,
        overlap_label: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        cfg = self.config
        mask = sequence_mask(lengths, noisy.size(1))

        diff = clean - enhanced
        asym = torch.where(diff > 0, cfg.alpha * diff, diff)
        feature = self.masked_mean(asym.pow(2), mask)
        identity = self.masked_mean((enhanced - noisy).pow(2), mask)

        if control.size(1) > 1:
            smooth_mask = mask[:, 1:] & mask[:, :-1]
            smooth = self.masked_mean((control[:, 1:] - control[:, :-1]).pow(2), smooth_mask)
        else:
            smooth = torch.zeros((), device=noisy.device, dtype=noisy.dtype)

        aux = torch.zeros((), device=noisy.device, dtype=noisy.dtype)
        if overlap_pred is not None and overlap_label is not None and cfg.aux_weight > 0:
            pred = overlap_pred.squeeze(-1).clamp(1e-5, 1 - 1e-5)
            bce = F.binary_cross_entropy(pred, overlap_label.float(), reduction="none")
            aux = self.masked_mean(bce, mask)

        total = cfg.feature_weight * feature + cfg.identity_weight * identity + cfg.smoothness_weight * smooth + cfg.aux_weight * aux
        stats = {k: float(v.detach().cpu()) for k, v in {
            "total": total, "feature": feature, "identity": identity, "smoothness": smooth, "aux": aux
        }.items()}
        return total, stats
