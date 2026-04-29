"""Whisper-compatible 80-bin log-mel features for VoiceFilter experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torchaudio


@dataclass
class WhisperFeatureConfig:
    sample_rate: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    win_length: int = 400
    n_mels: int = 80
    max_frames: int = 3000
    use_openai_mel_filters: bool = True


class WhisperMelExtractor(nn.Module):
    """Torch Whisper-style feature extractor.

    Returns variable-length log-mel features shaped ``(T, 80)``.  Call
    ``pad_or_trim_log_mel`` only when feeding features into Whisper ASR.
    """

    def __init__(self, config: WhisperFeatureConfig = WhisperFeatureConfig()):
        super().__init__()
        self.config = config
        self.register_buffer("window", torch.hann_window(config.win_length), persistent=False)
        self.register_buffer("mel_filters", self._build_mel_filters(config), persistent=False)

    @staticmethod
    def _build_mel_filters(config: WhisperFeatureConfig) -> torch.Tensor:
        if config.use_openai_mel_filters:
            try:
                from whisper.audio import mel_filters

                return mel_filters(torch.device("cpu"), config.n_mels).float()
            except Exception:
                pass

        fb = torchaudio.functional.melscale_fbanks(
            n_freqs=config.n_fft // 2 + 1,
            f_min=0.0,
            f_max=float(config.sample_rate) / 2.0,
            n_mels=config.n_mels,
            sample_rate=config.sample_rate,
            norm="slaney",
            mel_scale="slaney",
        ).float()
        return fb.transpose(0, 1).contiguous()

    @property
    def output_dim(self) -> int:
        return self.config.n_mels

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.waveform_to_log_mel(waveform)

    def waveform_to_log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 2:
            waveform = waveform.mean(dim=0)
        if waveform.dim() != 1:
            raise ValueError(f"Expected waveform (N,) or (C,N), got {tuple(waveform.shape)}")
        waveform = waveform.float()

        stft = torch.stft(
            waveform,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            window=self.window.to(waveform.device, waveform.dtype),
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )

        mag = stft[..., :-1].abs().pow(2.0)
        mel = self.mel_filters.to(waveform.device, waveform.dtype) @ mag
        log_spec = torch.clamp(mel, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec.transpose(0, 1).contiguous()


def load_audio(path: str, sample_rate: int = 16000, device: Optional[torch.device] = None) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if wav.dim() == 2:
        wav = wav.mean(dim=0)
    else:
        wav = wav.reshape(-1)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    return wav.to(device) if device is not None else wav


def pad_or_trim_log_mel(log_mel: torch.Tensor, max_frames: int = 3000, pad_value: float = 0.0) -> torch.Tensor:
    """Convert ``(T,80)`` or ``(B,T,80)`` to Whisper input shape."""
    single = False
    if log_mel.dim() == 2:
        log_mel = log_mel.unsqueeze(0)
        single = True
    if log_mel.dim() != 3 or log_mel.size(-1) != 80:
        raise ValueError(f"Expected (T,80) or (B,T,80), got {tuple(log_mel.shape)}")
    b, t, f = log_mel.shape
    out = torch.full((b, max_frames, f), pad_value, dtype=log_mel.dtype, device=log_mel.device)
    n = min(t, max_frames)
    out[:, :n] = log_mel[:, :n]
    out = out.transpose(1, 2).contiguous()
    return out[0] if single else out


def pad_feature_list(features: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    if not features:
        raise ValueError("empty feature list")
    f = int(features[0].size(-1))
    tmax = max(int(x.size(0)) for x in features)
    out = torch.zeros(len(features), tmax, f, dtype=features[0].dtype, device=features[0].device)
    lengths = torch.zeros(len(features), dtype=torch.long, device=features[0].device)
    for i, x in enumerate(features):
        t = int(x.size(0))
        out[i, :t] = x
        lengths[i] = t
    return out, lengths


def crop_pair(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n = min(int(a.size(0)), int(b.size(0)))
    return a[:n], b[:n]


def align_to_length(x: torch.Tensor, length: int) -> torch.Tensor:
    if x.size(0) >= length:
        return x[:length]
    pad = torch.zeros(length - x.size(0), x.size(1), dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=0)


def sequence_mask(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    if max_len is None:
        max_len = int(lengths.max().item())
    return torch.arange(max_len, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)


def activity_labels_from_logmel(log_mel: torch.Tensor, lengths: torch.Tensor, quantile: float = 0.60) -> torch.Tensor:
    labels = torch.zeros(log_mel.shape[:2], dtype=torch.float32, device=log_mel.device)
    energy = log_mel.mean(dim=-1)
    for i in range(log_mel.size(0)):
        n = int(lengths[i].item())
        if n > 0:
            thr = torch.quantile(energy[i, :n].detach(), quantile)
            labels[i, :n] = (energy[i, :n] > thr).float()
    return labels


def config_to_dict(config: WhisperFeatureConfig) -> dict:
    return asdict(config)
