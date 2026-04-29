"""Train the Whisper-compatible VoiceFilter-Lite frontend.

Supports MiniLibriMix, Libri2Mix, and Libri3Mix via `--data_root`,
`--num_speakers`, and multi-split / multi-type / multi-speaker-count
flags that feed `build_cases_multi`. Single-split args (`--train_split`,
`--val_split`, `--mix_type`) remain as fallbacks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchaudio
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_vf.data import MiniCase, build_cases_multi
from whisper_vf.features import (
    WhisperFeatureConfig, WhisperMelExtractor, activity_labels_from_logmel,
    align_to_length, crop_pair, load_audio, pad_feature_list, sequence_mask,
)
from whisper_vf.losses import WhisperVFLoss, WhisperVFLossConfig
from whisper_vf.model import WhisperVFConfig, WhisperVoiceFilterLite, config_to_dict, count_parameters
from whisper_vf.speaker import SpeakerEmbeddingCache, _drop_speechbrain_lazy_modules


def _preload_torch_dynamo_before_speechbrain() -> None:
    """
    PyTorch optimizer construction lazily imports torch._dynamo.
    On Windows, doing that after SpeechBrain registered lazy optional modules
    can accidentally trigger speechbrain.integrations.k2_fsa.

    So we import torch._dynamo before constructing the SpeechBrain speaker encoder.
    """
    try:
        import torch._dynamo
    except Exception as e:
        print(f"[warn] Could not preload torch._dynamo: {e}")


def load_and_mix_audio(
    paths: Sequence[Path],
    sample_rate: int,
    device: torch.device,
) -> torch.Tensor:
    """Load all wavs, zero-pad to the max length, and sum.

    Used to build a composite interference signal from per-case
    `interference_paths` (other speakers + optional WHAM noise). Feature
    extraction then runs on the sum, so the aux overlap head sees the
    union of all non-target energy.
    """
    waves: List[torch.Tensor] = []

    for path in paths:
        wav = load_audio(str(path), sample_rate, device)
        waves.append(wav)

    if not waves:
        return torch.zeros(1, device=device)

    max_len = max(int(w.numel()) for w in waves)

    out = torch.zeros(max_len, device=device)

    for w in waves:
        out[: w.numel()] += w

    return out


@torch.no_grad()
def case_features(
    case: MiniCase,
    extractor: WhisperMelExtractor,
    feature_device: torch.device,
    model_device: torch.device,
    segment_frames: int = 0,
):
    sr = extractor.config.sample_rate

    noisy_wav = load_audio(str(case.mix_path), sr, feature_device)
    clean_wav = load_audio(str(case.clean_path), sr, feature_device)
    interference_wav = load_and_mix_audio(case.interference_paths, sr, feature_device)

    noisy = extractor(noisy_wav).to(model_device)
    clean = extractor(clean_wav).to(model_device)
    interference = extractor(interference_wav).to(model_device)

    n = min(int(noisy.size(0)), int(clean.size(0)), int(interference.size(0)))
    noisy = noisy[:n]
    clean = clean[:n]
    interference = interference[:n]

    if segment_frames > 0 and n > segment_frames:
        start = random.randint(0, n - segment_frames)
        end = start + segment_frames
        noisy = noisy[start:end]
        clean = clean[start:end]
        interference = interference[start:end]

    return noisy, clean, interference


def make_batch(
    cases: Sequence[MiniCase],
    extractor,
    spk_cache,
    feature_device,
    model_device,
    segment_frames: int = 0,
):
    noisy_l: List[torch.Tensor] = []
    clean_l: List[torch.Tensor] = []
    interference_l: List[torch.Tensor] = []
    dvec_l: List[torch.Tensor] = []

    for c in cases:
        n, cl, interference = case_features(
            c,
            extractor,
            feature_device,
            model_device,
            segment_frames=segment_frames,
        )

        noisy_l.append(n)
        clean_l.append(cl)
        interference_l.append(interference)
        dvec_l.append(spk_cache.embed_file(c.enrollment_path))

    noisy, lengths = pad_feature_list(noisy_l)
    clean, _ = pad_feature_list(clean_l)
    interference, _ = pad_feature_list(interference_l)

    dvec = torch.stack(dvec_l).float().to(model_device)
    labels = activity_labels_from_logmel(interference, lengths)

    return noisy, clean, lengths, dvec, labels


def batches(cases, batch_size, shuffle, seed):
    idx = list(range(len(cases)))
    if shuffle:
        rng = random.Random(seed); rng.shuffle(idx)
    for s in range(0, len(idx), batch_size):
        yield [cases[i] for i in idx[s:s+batch_size]]


def _masked_feature_mean(values: torch.Tensor, valid_frames: torch.Tensor) -> torch.Tensor:
    mask = valid_frames
    while mask.dim() < values.dim():
        mask = mask.unsqueeze(-1)
    mask = mask.to(values.device, values.dtype)
    denom = mask.expand_as(values).sum().clamp_min(1e-8)
    return (values * mask).sum() / denom


def maybe_log_train_debug(
    args,
    epoch: int,
    batch_idx: int,
    global_batch: int,
    loss: torch.Tensor,
    noisy: torch.Tensor,
    clean: torch.Tensor,
    control: torch.Tensor,
    lengths: torch.Tensor,
) -> None:
    every = int(args.debug_train_metrics_every)
    if every <= 0:
        return
    if global_batch != 1 and global_batch % every != 0:
        return

    with torch.no_grad():
        valid = sequence_mask(lengths, noisy.size(1))
        target_delta = clean - noisy
        cap = max(float(args.max_residual), 1e-8)
        metrics = {
            "epoch": int(epoch),
            "batch": int(batch_idx),
            "global_batch": int(global_batch),
            "loss": float(loss.detach().cpu()),
            "mean_abs_target_delta": float(_masked_feature_mean(target_delta.abs(), valid).cpu()),
            "frac_target_needs_more_than_cap": float(
                _masked_feature_mean((target_delta.abs() > cap).float(), valid).cpu()
            ),
            "mean_abs_control": float(_masked_feature_mean(control.abs(), valid).cpu()),
            "frac_control_saturated": float(
                _masked_feature_mean((control.abs() > 0.95 * cap).float(), valid).cpu()
            ),
        }
    print(f"[debug-train] {json.dumps(metrics, sort_keys=True)}", flush=True)


# =============================================================================
# DataLoader-based path (parallel disk I/O)
#
# Activated when --num_workers > 0. Workers read raw wavs from disk and the
# precomputed speaker .npy from the cache directory. Feature extraction
# (Whisper log-mel) and all GPU work stay on the main thread.
#
# The cache lookup matches SpeakerEmbeddingCache.cache_path() exactly so
# entries written by scripts/precompute_librimix_speaker_embeddings.py are
# discoverable from worker processes (which can't share the encoder
# instance).
# =============================================================================


_WHISPER_HOP_LENGTH = 160  # samples at 16 kHz; 1 frame == 10 ms


def _speaker_cache_path(cache_dir: Path, wav_path: Path, backend: str = "speechbrain") -> Path:
    """Mirror of SpeakerEmbeddingCache.cache_path() usable from workers."""
    p = Path(wav_path)
    st = p.stat()
    key = f"{p.resolve()}::{st.st_mtime_ns}::{st.st_size}::{backend}"
    return Path(cache_dir) / (hashlib.md5(key.encode()).hexdigest() + ".npy")


class LibriMixWaveDataset(torch.utils.data.Dataset):
    """Per-case raw-waveform dataset for parallel disk reads via DataLoader.

    `__getitem__` returns four CPU tensors (no GPU calls): noisy_wav,
    clean_wav, summed_interference_wav, and the precomputed dvec loaded
    from the speaker .npy cache.

    Audio-level random cropping happens here so transferred tensors are
    short. Feature extraction (mel) is left to the main thread.
    """

    def __init__(
        self,
        cases: Sequence[MiniCase],
        sample_rate: int,
        speaker_cache_dir: Path,
        segment_frames: int = 0,
        speaker_backend: str = "speechbrain",
    ):
        self.cases = list(cases)
        self.sample_rate = int(sample_rate)
        self.speaker_cache_dir = Path(speaker_cache_dir)
        self.segment_samples = int(segment_frames) * _WHISPER_HOP_LENGTH if segment_frames > 0 else 0
        self.speaker_backend = speaker_backend

    def __len__(self) -> int:
        return len(self.cases)

    def _load_wav_cpu(self, path: Path) -> torch.Tensor:
        wav, sr = torchaudio.load(str(path))
        wav = wav.mean(dim=0) if wav.dim() == 2 else wav.reshape(-1)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        return wav.float().contiguous()

    def __getitem__(self, idx: int):
        c = self.cases[idx]

        noisy = self._load_wav_cpu(c.mix_path)
        clean = self._load_wav_cpu(c.clean_path)

        if c.interference_paths:
            iws = [self._load_wav_cpu(p) for p in c.interference_paths]
            max_len = max(int(w.numel()) for w in iws)
            interference = torch.zeros(max_len)
            for w in iws:
                interference[: w.numel()] += w
        else:
            interference = torch.zeros(1)

        n = min(int(noisy.numel()), int(clean.numel()), int(interference.numel()))
        noisy = noisy[:n]
        clean = clean[:n]
        interference = interference[:n]

        if self.segment_samples > 0 and n > self.segment_samples:
            start = random.randint(0, n - self.segment_samples)
            end = start + self.segment_samples
            noisy = noisy[start:end]
            clean = clean[start:end]
            interference = interference[start:end]

        cp = _speaker_cache_path(self.speaker_cache_dir, c.enrollment_path, self.speaker_backend)
        if not cp.exists():
            raise FileNotFoundError(
                f"Speaker cache miss for {c.enrollment_path} -> {cp}. "
                f"Run scripts/precompute_librimix_speaker_embeddings.py first."
            )
        dvec = torch.from_numpy(np.load(cp).astype("float32"))

        return noisy, clean, interference, dvec


def collate_waves(items):
    """Collate fn paired with LibriMixWaveDataset."""
    noisy_l, clean_l, interference_l, dvec_l = zip(*items)
    return list(noisy_l), list(clean_l), list(interference_l), torch.stack(dvec_l)


@torch.no_grad()
def featurize_batch(
    noisy_waves: List[torch.Tensor],
    clean_waves: List[torch.Tensor],
    interference_waves: List[torch.Tensor],
    dvec: torch.Tensor,
    extractor: WhisperMelExtractor,
    feature_device: torch.device,
    model_device: torch.device,
):
    """Run mel extraction on already-loaded raw waves, then pad and label."""
    noisy_feats: List[torch.Tensor] = []
    clean_feats: List[torch.Tensor] = []
    interf_feats: List[torch.Tensor] = []

    for nw, cw, iw in zip(noisy_waves, clean_waves, interference_waves):
        noisy_feats.append(extractor(nw.to(feature_device)).to(model_device))
        clean_feats.append(extractor(cw.to(feature_device)).to(model_device))
        interf_feats.append(extractor(iw.to(feature_device)).to(model_device))

    noisy, lengths = pad_feature_list(noisy_feats)
    clean, _ = pad_feature_list(clean_feats)
    interference, _ = pad_feature_list(interf_feats)

    dvec = dvec.float().to(model_device)
    labels = activity_labels_from_logmel(interference, lengths)

    return noisy, clean, lengths, dvec, labels


@torch.no_grad()
def validate_dataloader(
    model,
    loader,
    extractor,
    criterion,
    feature_device,
    device,
    val_limit: int = 0,
):
    """DataLoader-driven validation loop. Mirrors validate() output shape."""
    model.eval()
    totals = {"total": 0.0, "feature": 0.0, "identity": 0.0, "smoothness": 0.0, "aux": 0.0}
    n = 0
    seen = 0
    for batch in loader:
        noisy_l, clean_l, interf_l, dvec_raw = batch
        noisy, clean, lengths, dvec, labels = featurize_batch(
            noisy_l, clean_l, interf_l, dvec_raw,
            extractor, feature_device, device,
        )
        enhanced, overlap, control, _ = model(noisy, dvec)
        _, stats = criterion(noisy, clean, enhanced, control, lengths, overlap, labels)
        for k in totals:
            totals[k] += stats[k]
        n += 1
        seen += int(noisy.size(0))
        if val_limit > 0 and seen >= val_limit:
            break
    return {k: v / max(1, n) for k, v in totals.items()}


@torch.no_grad()
def validate(model, cases, extractor, spk_cache, criterion, args, feature_device, device):
    model.eval()
    totals = {"total": 0, "feature": 0, "identity": 0, "smoothness": 0, "aux": 0}
    n = 0
    use = cases if args.val_limit <= 0 else cases[:args.val_limit]
    for bc in batches(use, args.batch_size, False, args.seed):
        noisy, clean, lengths, dvec, labels = make_batch(
            bc,
            extractor,
            spk_cache,
            feature_device,
            device,
            segment_frames=0,
        )
        enhanced, overlap, control, _ = model(noisy, dvec)
        _, stats = criterion(noisy, clean, enhanced, control, lengths, overlap, labels)
        for k in totals: totals[k] += stats[k]
        n += 1
    return {k: v / max(1, n) for k, v in totals.items()}


def save(path, model, opt, epoch, val, model_cfg, feat_cfg, loss_cfg, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "val_stats": val,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "model_config": config_to_dict(model_cfg),
        "feature_config": feat_cfg.__dict__,
        "loss_config": loss_cfg.__dict__,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }, path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--minilibrimix_root", type=Path, default=Path("data_whisper_vf/MiniLibriMix"))
    p.add_argument(
        "--data_root",
        type=Path,
        default=None,
        help="Generic dataset root. Overrides --minilibrimix_root. "
             "Can point to MiniLibriMix or Libri2Mix/wav16k/max.",
    )
    p.add_argument("--train_split", default="train")
    p.add_argument("--val_split", default="val")
    p.add_argument("--mix_type", choices=["mix_clean", "mix_both", "mix_single"], default="mix_clean")

    p.add_argument(
        "--train_splits",
        nargs="+",
        default=None,
        help="Multi-split training (e.g. train-100 train-360). Overrides --train_split.",
    )
    p.add_argument(
        "--val_splits",
        nargs="+",
        default=None,
        help="Multi-split validation (e.g. dev). Overrides --val_split.",
    )
    p.add_argument(
        "--mix_types",
        nargs="+",
        default=None,
        help="Multi-type training (e.g. mix_clean mix_both mix_single). Overrides --mix_type.",
    )
    p.add_argument(
        "--num_speakers",
        nargs="+",
        type=int,
        default=[2],
        help="Speaker counts to include (e.g. 2 3 for Libri2Mix + Libri3Mix).",
    )
    p.add_argument("--librimix_mode", type=str, default="max", choices=["max", "min"])
    p.add_argument("--sample_rate", type=int, default=16000)

    p.add_argument("--exp_dir", type=Path, default=Path("exp/whisper_vf_small"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument(
        "--segment_frames",
        type=int,
        default=0,
        help="Random training crop length in Whisper frames. 300 = about 3 seconds. "
             "0 means full utterance.",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument(
        "--accum_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps. Effective batch size is batch_size * accum_steps.",
    )
    p.add_argument(
        "--debug_train_metrics_every",
        type=int,
        default=0,
        help="Print residual/target debug metrics every N train batches. 0 disables.",
    )
    p.add_argument("--train_limit", type=int, default=0)
    p.add_argument("--val_limit", type=int, default=0)
    p.add_argument("--hidden_size", type=int, default=384)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--mode", choices=["residual", "mask"], default="residual")
    p.add_argument("--max_residual", type=float, default=0.25)
    p.add_argument("--speaker_backend", choices=["speechbrain", "resemblyzer"], default="speechbrain")
    p.add_argument("--speaker_device", default="cpu")
    p.add_argument("--speaker_cache", type=Path, default=Path("cache/whisper_vf_speaker"))
    p.add_argument("--alpha", type=float, default=4.0)
    p.add_argument("--identity_weight", type=float, default=0.05)
    p.add_argument("--smoothness_weight", type=float, default=0.02)
    p.add_argument("--aux_weight", type=float, default=0.05)
    p.add_argument("--device", default="cuda")
    p.add_argument("--feature_device", default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--early_stop_patience", type=int, default=0)
    p.add_argument("--early_stop_min_delta", type=float, default=0.0)

    p.add_argument(
        "--adaptive_suppression",
        action="store_true",
        help="Train with VoiceFilter-Lite adaptive suppression. The residual/mask is "
             "modulated by the overlap head, jointly optimised with the rest of the "
             "frontend. Saved into the checkpoint's model_config so it persists across "
             "load/save.",
    )
    p.add_argument("--adaptive_w_n", type=float, default=0.0)
    p.add_argument("--adaptive_w_o", type=float, default=1.0)

    p.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader worker count. 0 keeps the legacy serial loop. "
             ">0 enables parallel disk I/O via torch.utils.data.DataLoader; "
             "requires the speaker cache to be warm "
             "(scripts/precompute_librimix_speaker_embeddings.py).",
    )
    p.add_argument(
        "--prefetch_factor",
        type=int,
        default=4,
        help="Per-worker prefetched batches. Ignored when --num_workers=0.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    feature_device = device if args.feature_device == "auto" else torch.device(args.feature_device)
    print(f"[device] model={device}, features={feature_device}, speaker={args.speaker_device}")

    _preload_torch_dynamo_before_speechbrain()

    data_root = args.data_root if args.data_root is not None else args.minilibrimix_root

    train_splits = args.train_splits if args.train_splits is not None else [args.train_split]
    val_splits = args.val_splits if args.val_splits is not None else [args.val_split]
    mix_types = args.mix_types if args.mix_types is not None else [args.mix_type]

    print(f"[data] root={data_root}")
    print(f"[data] train_splits={train_splits} val_splits={val_splits}")
    print(f"[data] mix_types={mix_types} num_speakers={args.num_speakers} mode={args.librimix_mode}")

    train_cases = build_cases_multi(
        root=data_root,
        splits=train_splits,
        mix_types=mix_types,
        num_speakers_list=args.num_speakers,
        transcripts=None,
        require_transcript=False,
        max_examples=args.train_limit,
        seed=args.seed,
        compute_duration=False,
        sample_rate=args.sample_rate,
        mode=args.librimix_mode,
    )

    val_cases = build_cases_multi(
        root=data_root,
        splits=val_splits,
        mix_types=mix_types,
        num_speakers_list=args.num_speakers,
        transcripts=None,
        require_transcript=False,
        max_examples=args.val_limit,
        seed=args.seed,
        compute_duration=False,
        sample_rate=args.sample_rate,
        mode=args.librimix_mode,
    )
    print(f"[data] train={len(train_cases)} val={len(val_cases)}")

    feat_cfg = WhisperFeatureConfig()
    extractor = WhisperMelExtractor(feat_cfg).to(feature_device).eval()
    spk_cache = SpeakerEmbeddingCache(args.speaker_backend, args.speaker_device, args.speaker_cache, feat_cfg.sample_rate)

    _drop_speechbrain_lazy_modules()

    model_cfg = WhisperVFConfig(
        speaker_dim=spk_cache.embedding_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        mode=args.mode,
        max_residual=args.max_residual,
        adaptive_suppression=bool(args.adaptive_suppression),
        adaptive_w_n=float(args.adaptive_w_n),
        adaptive_w_o=float(args.adaptive_w_o),
    )
    if model_cfg.adaptive_suppression:
        print(f"[adaptive] suppression ON during training  "
              f"w_n={model_cfg.adaptive_w_n}  w_o={model_cfg.adaptive_w_o}")
    model = WhisperVoiceFilterLite(model_cfg).to(device)
    print(f"[model] trainable params={count_parameters(model):,}")

    loss_cfg = WhisperVFLossConfig(
        alpha=args.alpha,
        identity_weight=args.identity_weight,
        smoothness_weight=args.smoothness_weight,
        aux_weight=args.aux_weight,
    )
    criterion = WhisperVFLoss(loss_cfg)

    _drop_speechbrain_lazy_modules()

    accum_steps = max(1, int(args.accum_steps))
    train_batches_per_epoch = math.ceil(len(train_cases) / max(1, args.batch_size))
    opt_steps_per_epoch = math.ceil(train_batches_per_epoch / accum_steps)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = max(1, args.epochs * opt_steps_per_epoch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=args.min_lr)
    print(
        f"[optim] batch_size={args.batch_size} accum_steps={accum_steps} "
        f"effective_batch={args.batch_size * accum_steps} "
        f"batches/epoch={train_batches_per_epoch} optimizer_steps/epoch={opt_steps_per_epoch}"
    )

    args.exp_dir.mkdir(parents=True, exist_ok=True)
    with open(args.exp_dir / "run_args.json", "w", encoding="utf-8") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, f, indent=2)

    use_dataloader = int(args.num_workers) > 0
    train_loader: Optional[torch.utils.data.DataLoader] = None
    val_loader: Optional[torch.utils.data.DataLoader] = None

    if use_dataloader:
        # Pre-flight: confirm at least one cached speaker embedding exists.
        sample_path = train_cases[0].enrollment_path
        sample_cp = _speaker_cache_path(args.speaker_cache, sample_path, args.speaker_backend)
        if not sample_cp.exists():
            raise SystemExit(
                f"--num_workers={args.num_workers} requires a warm speaker cache. "
                f"Probe miss: {sample_cp}\n"
                f"Run: python scripts/precompute_librimix_speaker_embeddings.py "
                f"--data_root <root> --speaker_cache {args.speaker_cache}"
            )

        train_dataset = LibriMixWaveDataset(
            cases=train_cases,
            sample_rate=feat_cfg.sample_rate,
            speaker_cache_dir=args.speaker_cache,
            segment_frames=args.segment_frames,
            speaker_backend=args.speaker_backend,
        )
        val_dataset = LibriMixWaveDataset(
            cases=val_cases,
            sample_rate=feat_cfg.sample_rate,
            speaker_cache_dir=args.speaker_cache,
            segment_frames=0,
            speaker_backend=args.speaker_backend,
        )

        loader_kwargs = dict(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            collate_fn=collate_waves,
            persistent_workers=True,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, shuffle=True, **loader_kwargs
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, shuffle=False, **loader_kwargs
        )
        print(f"[loader] DataLoader path: num_workers={args.num_workers} "
              f"prefetch_factor={args.prefetch_factor} pin_memory={loader_kwargs['pin_memory']}")
    else:
        print("[loader] Legacy serial loop (--num_workers=0).")

    best = float("inf")
    best_epoch = 0
    bad_epochs = 0
    global_batch = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0; nb = 0
        opt.zero_grad(set_to_none=True)
        if use_dataloader:
            epoch_batches = len(train_loader)
            for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"epoch {ep}", total=epoch_batches), start=1):
                global_batch += 1
                noisy_l, clean_l, interf_l, dvec_raw = batch
                noisy, clean, lengths, dvec, labels = featurize_batch(
                    noisy_l, clean_l, interf_l, dvec_raw,
                    extractor, feature_device, device,
                )
                enhanced, overlap, control, _ = model(noisy, dvec)
                loss, stats = criterion(noisy, clean, enhanced, control, lengths, overlap, labels)
                maybe_log_train_debug(args, ep, batch_idx, global_batch, loss, noisy, clean, control, lengths)
                (loss / accum_steps).backward()
                if batch_idx % accum_steps == 0 or batch_idx == epoch_batches:
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step(); sched.step()
                    opt.zero_grad(set_to_none=True)
                total += float(loss.detach().cpu()); nb += 1
        else:
            epoch_batches = train_batches_per_epoch
            batch_iter = batches(train_cases, args.batch_size, True, args.seed + ep)
            for batch_idx, bc in enumerate(tqdm(batch_iter, desc=f"epoch {ep}", total=epoch_batches), start=1):
                global_batch += 1
                noisy, clean, lengths, dvec, labels = make_batch(
                    bc,
                    extractor,
                    spk_cache,
                    feature_device,
                    device,
                    segment_frames=args.segment_frames,
                )
                enhanced, overlap, control, _ = model(noisy, dvec)
                loss, stats = criterion(noisy, clean, enhanced, control, lengths, overlap, labels)
                maybe_log_train_debug(args, ep, batch_idx, global_batch, loss, noisy, clean, control, lengths)
                (loss / accum_steps).backward()
                if batch_idx % accum_steps == 0 or batch_idx == epoch_batches:
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step(); sched.step()
                    opt.zero_grad(set_to_none=True)
                total += float(loss.detach().cpu()); nb += 1
        if use_dataloader:
            val = validate_dataloader(
                model, val_loader, extractor, criterion,
                feature_device, device, val_limit=args.val_limit,
            )
        else:
            val = validate(model, val_cases, extractor, spk_cache, criterion, args, feature_device, device)
        print(f"[epoch {ep}] train={total/max(1,nb):.4f} val={val['total']:.4f} feature={val['feature']:.4f}")
        save(args.exp_dir / "latest.pt", model, opt, ep, val, model_cfg, feat_cfg, loss_cfg, args)
        save(args.exp_dir / f"epoch{ep:02d}.pt", model, opt, ep, val, model_cfg, feat_cfg, loss_cfg, args)
        if val["total"] < best - args.early_stop_min_delta:
            best = val["total"]
            best_epoch = ep
            bad_epochs = 0

            save(args.exp_dir / "best.pt", model, opt, ep, val, model_cfg, feat_cfg, loss_cfg, args)
            print(f"[best] {best:.4f}")
        else:
            bad_epochs += 1

            if args.early_stop_patience > 0:
                print(f"[early-stop] no improvement: {bad_epochs}/{args.early_stop_patience}")

                if bad_epochs >= args.early_stop_patience:
                    print(f"[early-stop] stopping at epoch {ep}; best epoch was {best_epoch}")
                    break
    print(f"[done] {args.exp_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
