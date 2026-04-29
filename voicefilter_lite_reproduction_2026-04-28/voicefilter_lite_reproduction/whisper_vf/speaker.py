"""Speaker embedding cache for ECAPA or Resemblyzer."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio


def _drop_speechbrain_lazy_modules() -> None:
    """
    Windows workaround.

    SpeechBrain registers some optional modules as LazyModule objects.
    PyTorch optimizer creation imports torch._dynamo, and torch._dynamo uses
    inspect.getmodule(...), which may touch those lazy modules.

    We do not use speechbrain.integrations.k2_fsa or deprecated
    speechbrain.pretrained here, so remove those lazy proxies.
    """
    import sys

    exact_targets = {
        "speechbrain.pretrained",
        "speechbrain.integrations.k2_fsa",
    }

    for name, module in list(sys.modules.items()):
        remove = False

        if name in exact_targets:
            remove = True

        if name.startswith("speechbrain.integrations.k2_fsa."):
            remove = True

        module_type = type(module)
        if (
            module_type.__name__ == "LazyModule"
            and module_type.__module__.startswith("speechbrain")
        ):
            remove = True

        if not remove:
            continue

        sys.modules.pop(name, None)

        if "." in name:
            parent_name, attr = name.rsplit(".", 1)
            parent = sys.modules.get(parent_name)
            if parent is not None and hasattr(parent, "__dict__"):
                parent.__dict__.pop(attr, None)

    for parent_name, attr in [
        ("speechbrain", "pretrained"),
        ("speechbrain.integrations", "k2_fsa"),
    ]:
        parent = sys.modules.get(parent_name)
        if parent is not None and hasattr(parent, "__dict__"):
            parent.__dict__.pop(attr, None)


_drop_optional_speechbrain_k2_lazy_modules = _drop_speechbrain_lazy_modules


class SpeakerEmbeddingCache:
    def __init__(
        self,
        backend: str = "speechbrain",
        device: str = "cpu",
        cache_dir: Optional[str | Path] = "cache/whisper_vf_speaker",
        sample_rate: int = 16000,
        normalize: bool = True,
    ):
        if backend not in {"speechbrain", "resemblyzer"}:
            raise ValueError("backend must be speechbrain or resemblyzer")
        self.backend = backend
        self.device = device
        self.sample_rate = sample_rate
        self.normalize = normalize
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        if backend == "speechbrain":
            try:
                from speechbrain.inference.classifiers import EncoderClassifier
            except ImportError:
                from speechbrain.pretrained import EncoderClassifier

            savedir = None if self.cache_dir is None else str(self.cache_dir / "speechbrain_ecapa")

            kwargs = dict(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=savedir,
                run_opts={"device": device},
            )

            try:
                from speechbrain.utils.fetching import LocalStrategy
                kwargs["local_strategy"] = LocalStrategy.COPY
            except Exception:
                pass

            self.encoder = EncoderClassifier.from_hparams(**kwargs)

            _drop_speechbrain_lazy_modules()
        else:
            from resemblyzer import VoiceEncoder
            self.encoder = VoiceEncoder(device=device)

    @property
    def embedding_dim(self) -> int:
        return 192 if self.backend == "speechbrain" else 256

    def cache_path(self, wav_path: str | Path) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        p = Path(wav_path)
        st = p.stat()
        key = f"{p.resolve()}::{st.st_mtime_ns}::{st.st_size}::{self.backend}"
        return self.cache_dir / (hashlib.md5(key.encode()).hexdigest() + ".npy")

    def load_wav_np(self, wav_path: str | Path) -> np.ndarray:
        wav, sr = torchaudio.load(str(wav_path))
        wav = wav.mean(dim=0) if wav.dim() == 2 else wav.reshape(-1)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        return wav.cpu().numpy().astype("float32")

    @torch.no_grad()
    def embed_file(self, wav_path: str | Path) -> torch.Tensor:
        cp = self.cache_path(wav_path)
        if cp is not None and cp.exists():
            return torch.from_numpy(np.load(cp).astype("float32"))

        wav_np = self.load_wav_np(wav_path)
        if self.backend == "resemblyzer":
            from resemblyzer import preprocess_wav
            wav = preprocess_wav(wav_np, source_sr=self.sample_rate)
            emb = self.encoder.embed_utterance(wav).astype("float32")
        else:
            sig = torch.from_numpy(wav_np).float().unsqueeze(0).to(self.device)
            emb = self.encoder.encode_batch(sig).squeeze().detach().cpu().numpy().astype("float32")

        if self.normalize:
            emb = emb / (np.linalg.norm(emb) + 1e-8)
        if cp is not None:
            np.save(cp, emb)
        return torch.from_numpy(emb)
