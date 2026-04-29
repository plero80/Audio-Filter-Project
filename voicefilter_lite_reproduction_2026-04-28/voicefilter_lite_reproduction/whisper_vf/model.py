"""Small speaker-conditioned frontend for Whisper log-mel features."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class WhisperVFConfig:
    feature_dim: int = 80
    speaker_dim: int = 192
    hidden_size: int = 384
    num_layers: int = 3
    dropout: float = 0.1
    mode: str = "residual"
    max_residual: float = 0.25
    mask_floor: float = 0.05
    aux_hidden: int = 64

    # Adaptive suppression (Google VoiceFilter-Lite, sec. 3.3.2). When True,
    # modulate the residual/mask by the overlap-head prediction so non-overlap
    # frames are protected from over-suppression. Disabled by default so the
    # forward() output is bit-identical to the pre-patch behavior; existing
    # checkpoints load fine because the new fields take their defaults.
    adaptive_suppression: bool = False
    adaptive_w_n: float = 0.0
    adaptive_w_o: float = 1.0


class WhisperVoiceFilterLite(nn.Module):
    """VoiceFilter-Lite style frontend for pretrained Whisper ASR."""

    def __init__(self, config: WhisperVFConfig = WhisperVFConfig()):
        super().__init__()
        if config.mode not in {"residual", "mask"}:
            raise ValueError("mode must be residual or mask")
        self.config = config
        self.input_norm = nn.LayerNorm(config.feature_dim)
        self.spk_norm = nn.LayerNorm(config.speaker_dim)
        self.lstm = nn.LSTM(
            input_size=config.feature_dim + config.speaker_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.enhance_head = nn.Linear(config.hidden_size, config.feature_dim)
        self.overlap_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.aux_hidden),
            nn.ReLU(),
            nn.Linear(config.aux_hidden, config.aux_hidden),
            nn.ReLU(),
            nn.Linear(config.aux_hidden, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        features: torch.Tensor,
        speaker_embedding: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        if features.dim() != 3:
            raise ValueError(f"features must be (B,T,F), got {tuple(features.shape)}")
        b, t, f = features.shape
        if f != self.config.feature_dim:
            raise ValueError(f"Expected F={self.config.feature_dim}, got {f}")

        speaker_embedding = speaker_embedding.to(features.device, features.dtype)
        if speaker_embedding.dim() == 1:
            speaker_embedding = speaker_embedding.unsqueeze(0)
        if speaker_embedding.size(0) == 1 and b > 1:
            speaker_embedding = speaker_embedding.expand(b, -1)
        if speaker_embedding.shape != (b, self.config.speaker_dim):
            raise ValueError(f"Expected speaker embedding {(b,self.config.speaker_dim)}, got {tuple(speaker_embedding.shape)}")

        x = self.input_norm(features)
        s = self.spk_norm(speaker_embedding).unsqueeze(1).expand(-1, t, -1)
        x = torch.cat([x, s], dim=-1)
        y, hidden = self.lstm(x, hidden) if hidden is not None else self.lstm(x)
        y = self.dropout(y)
        raw = self.enhance_head(y)
        overlap = self.overlap_head(y)

        if self.config.mode == "residual":
            control = self.config.max_residual * torch.tanh(raw)
            if self.config.adaptive_suppression:
                # alpha_t = w_n * (1 - p_t) + w_o * p_t
                alpha = self.config.adaptive_w_n * (1.0 - overlap) + self.config.adaptive_w_o * overlap
                control = alpha * control
            enhanced = features + control
        else:
            control = self.config.mask_floor + (1.0 - self.config.mask_floor) * torch.sigmoid(raw)
            if self.config.adaptive_suppression:
                alpha = self.config.adaptive_w_n * (1.0 - overlap) + self.config.adaptive_w_o * overlap
                control = alpha * control + (1.0 - alpha)  # blend toward identity (1)
            enhanced = features * control

        return enhanced, overlap, control, hidden


def config_to_dict(config: WhisperVFConfig) -> dict:
    return asdict(config)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
