"""N-speaker-aware dataset scanning for MiniLibriMix, Libri2Mix, and Libri3Mix."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torchaudio

from .metrics import normalize_text


ID_RE = re.compile(r"\d+-\d+-\d+")


@dataclass
class MixCase:
    mix_path: Path
    clean_path: Path
    source_paths: Tuple[Path, ...]
    interference_paths: Tuple[Path, ...]
    noise_path: Optional[Path]
    enrollment_path: Path

    target_index: int
    target_utt_id: str
    target_speaker: str

    reference: str = ""
    mix_id: str = ""
    duration_sec: float = 0.0
    num_speakers: int = 2
    mix_type: str = "mix_clean"
    split: str = ""

    @property
    def other_path(self) -> Path:
        """Back-compat accessor for 2-speaker code paths expecting other_path."""
        if self.interference_paths:
            return self.interference_paths[0]
        return self.clean_path


MiniCase = MixCase


def parse_ids(path: Path) -> List[str]:
    return ID_RE.findall(path.stem)


def read_librispeech_transcripts(root: str | Path | None) -> Dict[str, str]:
    if root is None:
        return {}

    root = Path(root)

    if (root / "LibriSpeech").exists():
        root = root / "LibriSpeech"

    out: Dict[str, str] = {}

    for p in sorted(root.rglob("*.trans.txt")):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                utt, txt = line.split(maxsplit=1)
                out[utt] = normalize_text(txt)

    return out


def _split_aliases(split: str) -> List[str]:
    s = split.lower()
    aliases = {s}

    if s in {"val", "valid", "validation", "dev"}:
        aliases |= {"val", "valid", "validation", "dev"}

    if s == "train":
        aliases |= {"train-100"}

    return sorted(aliases)


def _unique(paths: Iterable[Path]) -> List[Path]:
    seen = set()
    out = []

    for p in paths:
        key = str(p)
        if key in seen:
            continue

        seen.add(key)
        out.append(p)

    return out


def _base_candidates(
    root: Path,
    num_speakers: int,
    sample_rate: int,
    mode: str,
) -> List[Path]:
    sr_dir = f"wav{sample_rate // 1000}k"
    libri_dir = f"Libri{num_speakers}Mix"

    return _unique([
        root,
        root / "MiniLibriMix",
        root / libri_dir,
        root / libri_dir / sr_dir,
        root / libri_dir / sr_dir / mode,
        root / sr_dir,
        root / sr_dir / mode,
        root / mode,
    ])


def _candidate_split_dirs(
    root: Path,
    split: str,
    num_speakers: int,
    sample_rate: int,
    mode: str,
) -> List[Path]:
    aliases = _split_aliases(split)
    out: List[Path] = []

    for base in _base_candidates(root, num_speakers, sample_rate, mode):
        if not base.exists():
            continue

        if base.name.lower() in aliases:
            out.append(base)

        for alias in aliases:
            out.append(base / alias)

    return _unique(out)


def scan_items(
    root: str | Path,
    split: str,
    mix_type: str,
    num_speakers: int,
    sample_rate: int = 16000,
    mode: str = "max",
) -> List[Tuple[Path, Tuple[Path, ...], Optional[Path]]]:
    """Return [(mix_path, (s1, ..., sN), noise_path_or_None), ...]."""
    root = Path(root)
    out: List[Tuple[Path, Tuple[Path, ...], Optional[Path]]] = []

    for split_dir in _candidate_split_dirs(root, split, num_speakers, sample_rate, mode):
        mix_dir = split_dir / mix_type
        source_dirs = [split_dir / f"s{i + 1}" for i in range(num_speakers)]
        noise_dir = split_dir / "noise"

        if not mix_dir.exists():
            continue

        if not all(d.exists() for d in source_dirs):
            continue

        for mix_path in sorted(mix_dir.glob("*.wav")):
            source_paths = tuple(d / mix_path.name for d in source_dirs)

            if not all(p.exists() for p in source_paths):
                continue

            noise_path: Optional[Path] = noise_dir / mix_path.name

            if mix_type in {"mix_both", "mix_single"}:
                if not noise_path.exists():
                    continue
            else:
                noise_path = None

            out.append((mix_path, source_paths, noise_path))

    dedup: Dict[str, Tuple[Path, Tuple[Path, ...], Optional[Path]]] = {}
    for item in out:
        dedup[str(item[0].resolve())] = item

    return sorted(dedup.values(), key=lambda x: str(x[0]))


def scan_pairs(
    root: str | Path,
    split: str = "val",
    mix_type: str = "mix_clean",
    sample_rate: int = 16000,
    num_speakers: int = 2,
    mode: str = "max",
    allow_recursive_fallback: bool = True,
) -> List[Tuple[Path, Path, Path]]:
    """Backward-compatible 2-speaker view over scan_items.

    Returns the legacy 3-tuple shape (mix, s1, s2). Kept so that
    scripts/check_librimix.py and any older caller still works.
    """
    items = scan_items(
        root=root,
        split=split,
        mix_type=mix_type,
        num_speakers=num_speakers,
        sample_rate=sample_rate,
        mode=mode,
    )

    out: List[Tuple[Path, Path, Path]] = []
    for mix_path, sources, _ in items:
        if len(sources) < 2:
            continue
        out.append((mix_path, sources[0], sources[1]))

    if not out and allow_recursive_fallback:
        root_p = Path(root)
        aliases = set(_split_aliases(split))
        for wav in sorted(root_p.rglob("*.wav")):
            if wav.parent.name != mix_type:
                continue

            parts = {p.lower() for p in wav.parts}
            if not any(alias in parts for alias in aliases):
                continue

            s1 = wav.parent.parent / "s1" / wav.name
            s2 = wav.parent.parent / "s2" / wav.name

            if s1.exists() and s2.exists():
                out.append((wav, s1, s2))

    dedup: Dict[str, Tuple[Path, Path, Path]] = {}
    for item in out:
        dedup[str(item[0].resolve())] = item

    return sorted(dedup.values(), key=lambda x: str(x[0]))


def duration_sec(path: Path) -> float:
    info = torchaudio.info(str(path))
    return float(info.num_frames) / float(info.sample_rate)


duration = duration_sec


def build_speaker_index(
    items: Sequence[Tuple[Path, Tuple[Path, ...], Optional[Path]]],
    num_speakers: int,
) -> Dict[str, List[Tuple[str, Path]]]:
    index: Dict[str, List[Tuple[str, Path]]] = {}

    for mix_path, source_paths, _ in items:
        ids = parse_ids(mix_path)

        if len(ids) < num_speakers:
            continue

        for utt, path in zip(ids[:num_speakers], source_paths):
            speaker = utt.split("-")[0]
            index.setdefault(speaker, []).append((utt, path))

    return index


speaker_index = build_speaker_index


def choose_enrollment(
    index: Dict[str, List[Tuple[str, Path]]],
    speaker: str,
    utt: str,
    fallback: Path,
) -> Path:
    for other_utt, path in index.get(speaker, []):
        if other_utt != utt and path.exists():
            return path

    return fallback


def build_cases(
    root: str | Path,
    split: str = "dev",
    mix_type: str = "mix_clean",
    transcripts: Optional[Dict[str, str]] = None,
    require_transcript: bool = False,
    max_examples: int = 0,
    seed: int = 1337,
    compute_duration: bool = False,
    num_speakers: int = 2,
    sample_rate: int = 16000,
    mode: str = "max",
) -> List[MixCase]:
    items = scan_items(
        root=root,
        split=split,
        mix_type=mix_type,
        num_speakers=num_speakers,
        sample_rate=sample_rate,
        mode=mode,
    )

    if not items:
        raise RuntimeError(
            f"No LibriMix items found for root={root}, split={split}, "
            f"mix_type={mix_type}, num_speakers={num_speakers}, "
            f"sample_rate={sample_rate}, mode={mode}"
        )

    transcripts = transcripts or {}
    spk_index = build_speaker_index(items, num_speakers)
    cases: List[MixCase] = []

    for mix_path, source_paths, noise_path in items:
        ids = parse_ids(mix_path)

        if len(ids) < num_speakers:
            continue

        dur = duration_sec(mix_path) if compute_duration else 0.0

        if mix_type == "mix_single":
            target_indices = [0]
        else:
            target_indices = list(range(num_speakers))

        for target_idx in target_indices:
            utt = ids[target_idx]
            ref = transcripts.get(utt, "")

            if require_transcript and not ref:
                continue

            clean_path = source_paths[target_idx]
            speaker = utt.split("-")[0]

            interference: List[Path] = []

            if mix_type in {"mix_clean", "mix_both"}:
                for i, p in enumerate(source_paths):
                    if i != target_idx:
                        interference.append(p)

            if mix_type in {"mix_both", "mix_single"} and noise_path is not None:
                interference.append(noise_path)

            enrollment = choose_enrollment(
                index=spk_index,
                speaker=speaker,
                utt=utt,
                fallback=clean_path,
            )

            cases.append(MixCase(
                mix_path=mix_path,
                clean_path=clean_path,
                source_paths=source_paths,
                interference_paths=tuple(interference),
                noise_path=noise_path,
                enrollment_path=enrollment,
                target_index=target_idx + 1,
                target_utt_id=utt,
                target_speaker=speaker,
                reference=ref,
                mix_id=mix_path.stem,
                duration_sec=dur,
                num_speakers=num_speakers,
                mix_type=mix_type,
                split=split,
            ))

    if max_examples and len(cases) > max_examples:
        rng = random.Random(seed)
        rng.shuffle(cases)
        cases = sorted(cases[:max_examples], key=lambda c: (c.mix_id, c.target_index))

    return cases


def build_cases_multi(
    root: str | Path,
    splits: Sequence[str],
    mix_types: Sequence[str],
    num_speakers_list: Sequence[int],
    transcripts: Optional[Dict[str, str]] = None,
    require_transcript: bool = False,
    max_examples: int = 0,
    seed: int = 1337,
    compute_duration: bool = False,
    sample_rate: int = 16000,
    mode: str = "max",
) -> List[MixCase]:
    all_cases: List[MixCase] = []

    for split in splits:
        for mix_type in mix_types:
            for num_speakers in num_speakers_list:
                try:
                    cases = build_cases(
                        root=root,
                        split=split,
                        mix_type=mix_type,
                        transcripts=transcripts,
                        require_transcript=require_transcript,
                        max_examples=0,
                        seed=seed,
                        compute_duration=compute_duration,
                        num_speakers=num_speakers,
                        sample_rate=sample_rate,
                        mode=mode,
                    )
                except RuntimeError as e:
                    print(f"[warn] skipping bucket: {e}")
                    continue

                print(
                    f"[bucket] split={split} mix_type={mix_type} "
                    f"num_speakers={num_speakers}: cases={len(cases)}"
                )
                all_cases.extend(cases)

    if max_examples and len(all_cases) > max_examples:
        rng = random.Random(seed)
        rng.shuffle(all_cases)
        all_cases = sorted(
            all_cases[:max_examples],
            key=lambda c: (c.split, c.mix_type, c.num_speakers, c.mix_id, c.target_index),
        )

    if not all_cases:
        raise RuntimeError("No cases found in build_cases_multi().")

    return all_cases
