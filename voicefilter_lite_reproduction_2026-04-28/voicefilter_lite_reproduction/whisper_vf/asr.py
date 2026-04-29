"""Frozen pretrained Whisper ASR wrapper."""

from __future__ import annotations

from typing import List

import torch

from .features import pad_or_trim_log_mel
from .metrics import normalize_text


class OpenAIWhisperASR:
    def __init__(self, model_name: str = "small.en", device: str = "cuda", language: str = "en", beam_size: int = 1):
        try:
            import whisper
        except ImportError as e:
            raise ImportError("Install with: pip install openai-whisper") from e

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.whisper = whisper
        self.model = whisper.load_model(model_name, device=str(self.device))
        self.options = whisper.DecodingOptions(
            language=language,
            task="transcribe",
            fp16=self.device.type == "cuda",
            without_timestamps=True,
            beam_size=None if beam_size <= 1 else int(beam_size),
            temperature=0.0,
        )

    @torch.inference_mode()
    def transcribe_batch(self, features: torch.Tensor) -> List[str]:
        if features.dim() != 3:
            raise ValueError(f"Expected (B,T,80), got {tuple(features.shape)}")
        mel = pad_or_trim_log_mel(features).to(self.device)
        try:
            results = self.whisper.decode(self.model, mel, self.options)
            if isinstance(results, list):
                return [normalize_text(r.text) for r in results]
            return [normalize_text(results.text)]
        except Exception:
            out = []
            for i in range(mel.size(0)):
                out.append(normalize_text(self.whisper.decode(self.model, mel[i], self.options).text))
            return out
