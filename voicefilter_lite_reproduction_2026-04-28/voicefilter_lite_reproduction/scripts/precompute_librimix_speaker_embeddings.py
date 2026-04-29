#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tqdm import tqdm

from whisper_vf.data import build_cases_multi
from whisper_vf.speaker import SpeakerEmbeddingCache


def main() -> None:
    p = argparse.ArgumentParser()

    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["train-100", "train-360", "dev", "test"])
    p.add_argument("--mix_types", nargs="+", default=["mix_clean", "mix_both", "mix_single"])
    p.add_argument("--num_speakers", nargs="+", type=int, default=[2, 3])
    p.add_argument("--mode", type=str, default="max")
    p.add_argument("--sample_rate", type=int, default=16000)

    p.add_argument("--speaker_backend", type=str, default="speechbrain")
    p.add_argument("--speaker_device", type=str, default="cuda")
    p.add_argument("--speaker_cache", type=Path, default=Path("cache/whisper_vf_speaker_librimix_full"))

    args = p.parse_args()

    cases = build_cases_multi(
        root=args.data_root,
        splits=args.splits,
        mix_types=args.mix_types,
        num_speakers_list=args.num_speakers,
        transcripts=None,
        require_transcript=False,
        compute_duration=False,
        sample_rate=args.sample_rate,
        mode=args.mode,
    )

    paths = sorted({str(c.enrollment_path) for c in cases})

    print(f"[cases] {len(cases)}")
    print(f"[unique enrollment paths] {len(paths)}")

    cache = SpeakerEmbeddingCache(
        backend=args.speaker_backend,
        device=args.speaker_device,
        cache_dir=args.speaker_cache,
        sample_rate=args.sample_rate,
    )

    for path in tqdm(paths, desc="speaker embeddings"):
        cache.embed_file(Path(path))

    print("[done]")


if __name__ == "__main__":
    main()
