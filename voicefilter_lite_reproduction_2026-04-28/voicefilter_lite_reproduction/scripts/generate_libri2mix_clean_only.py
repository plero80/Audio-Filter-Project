from __future__ import annotations

import argparse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm


METADATA_URLS = {
    "train-100": "https://raw.githubusercontent.com/JorisCos/LibriMix/master/metadata/Libri2Mix/libri2mix_train-clean-100.csv",
    "dev": "https://raw.githubusercontent.com/JorisCos/LibriMix/master/metadata/Libri2Mix/libri2mix_dev-clean.csv",
    "test": "https://raw.githubusercontent.com/JorisCos/LibriMix/master/metadata/Libri2Mix/libri2mix_test-clean.csv",
}

METADATA_FILES = {
    "train-100": "libri2mix_train-clean-100.csv",
    "dev": "libri2mix_dev-clean.csv",
    "test": "libri2mix_test-clean.csv",
}


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] metadata exists: {dest}")
        return

    print(f"[download] {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"[ok] saved: {dest}")


def rel_path(root: Path, value: str) -> Path:
    """
    Metadata paths are normally like:
      train-clean-100/19/198/19-198-0000.flac

    This also tolerates paths that already start with LibriSpeech/.
    """
    clean = str(value).replace("\\", "/").strip()
    parts = [p for p in clean.split("/") if p]

    if parts and parts[0] == "LibriSpeech":
        parts = parts[1:]

    return root.joinpath(*parts)


def fit_lengths(s1: np.ndarray, s2: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    if mode == "min":
        n = min(len(s1), len(s2))
        return s1[:n], s2[:n]

    if mode == "max":
        n = max(len(s1), len(s2))
        s1 = np.pad(s1, (0, n - len(s1)), mode="constant")
        s2 = np.pad(s2, (0, n - len(s2)), mode="constant")
        return s1, s2

    raise ValueError(f"Unsupported mode: {mode}")


def read_mono(path: Path, expected_sr: int) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)

    if sr != expected_sr:
        raise RuntimeError(f"Expected {expected_sr} Hz but got {sr} Hz for {path}")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    return audio.astype("float32", copy=False)


def generate_one(job: Dict[str, object]) -> Tuple[str, str]:
    row = job["row"]

    librispeech_root = Path(job["librispeech_root"])
    subset_dir = Path(job["subset_dir"])
    mode = str(job["mode"])
    sample_rate = int(job["sample_rate"])
    overwrite = bool(job["overwrite"])

    mix_id = str(row["mixture_ID"])
    filename = f"{mix_id}.wav"

    out_s1 = subset_dir / "s1" / filename
    out_s2 = subset_dir / "s2" / filename
    out_mix = subset_dir / "mix_clean" / filename

    if not overwrite and out_s1.exists() and out_s2.exists() and out_mix.exists():
        return mix_id, "skipped"

    src1_path = rel_path(librispeech_root, row["source_1_path"])
    src2_path = rel_path(librispeech_root, row["source_2_path"])

    if not src1_path.exists():
        raise FileNotFoundError(f"Missing source_1 file: {src1_path}")

    if not src2_path.exists():
        raise FileNotFoundError(f"Missing source_2 file: {src2_path}")

    s1 = read_mono(src1_path, sample_rate) * float(row["source_1_gain"])
    s2 = read_mono(src2_path, sample_rate) * float(row["source_2_gain"])

    s1, s2 = fit_lengths(s1, s2, mode)
    mix = s1 + s2

    sf.write(out_s1, s1, sample_rate)
    sf.write(out_s2, s2, sample_rate)
    sf.write(out_mix, mix, sample_rate)

    return mix_id, "created"


def generate_split(
    split: str,
    metadata_csv: Path,
    librispeech_root: Path,
    out_root: Path,
    sample_rate: int,
    mode: str,
    num_workers: int,
    overwrite: bool,
) -> None:
    wav_dir = f"wav{sample_rate // 1000}k"
    subset_dir = out_root / "Libri2Mix" / wav_dir / mode / split

    for sub in ["s1", "s2", "mix_clean"]:
        (subset_dir / sub).mkdir(parents=True, exist_ok=True)

    print(f"[read] {metadata_csv}")
    df = pd.read_csv(metadata_csv)

    required = [
        "mixture_ID",
        "source_1_path",
        "source_2_path",
        "source_1_gain",
        "source_2_gain",
    ]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise RuntimeError(f"Metadata file {metadata_csv} is missing columns: {missing}")

    jobs = [
        {
            "row": row,
            "librispeech_root": str(librispeech_root),
            "subset_dir": str(subset_dir),
            "mode": mode,
            "sample_rate": sample_rate,
            "overwrite": overwrite,
        }
        for row in df.to_dict("records")
    ]

    print(f"[generate] split={split} rows={len(jobs)} out={subset_dir}")

    counts = {"created": 0, "skipped": 0}

    if num_workers <= 1:
        iterator = (generate_one(job) for job in jobs)

        for _, status in tqdm(iterator, total=len(jobs), desc=split):
            counts[status] = counts.get(status, 0) + 1
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for _, status in tqdm(
                pool.map(generate_one, jobs, chunksize=8),
                total=len(jobs),
                desc=split,
            ):
                counts[status] = counts.get(status, 0) + 1

    print(f"[done] {split}: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--librispeech_root", type=Path, default=Path("data_librimix/LibriSpeech"))
    parser.add_argument("--out_root", type=Path, default=Path("data_librimix"))
    parser.add_argument("--metadata_dir", type=Path, default=Path("data_librimix/metadata/Libri2Mix"))

    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train-100", "dev", "test"],
        choices=list(METADATA_URLS.keys()),
    )

    parser.add_argument("--sample_rate", type=int, default=16000, choices=[16000])
    parser.add_argument("--mode", type=str, default="max", choices=["max", "min"])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if not args.librispeech_root.exists():
        raise FileNotFoundError(
            f"Missing LibriSpeech root: {args.librispeech_root}. "
            f"Run scripts/download_librispeech_for_librimix.py first."
        )

    args.metadata_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        metadata_csv = args.metadata_dir / METADATA_FILES[split]
        download(METADATA_URLS[split], metadata_csv)

        generate_split(
            split=split,
            metadata_csv=metadata_csv,
            librispeech_root=args.librispeech_root,
            out_root=args.out_root,
            sample_rate=args.sample_rate,
            mode=args.mode,
            num_workers=args.num_workers,
            overwrite=args.overwrite,
        )

    print("[done] Libri2Mix clean-only generated at:")
    print(args.out_root / "Libri2Mix" / f"wav{args.sample_rate // 1000}k" / args.mode)


if __name__ == "__main__":
    main()
