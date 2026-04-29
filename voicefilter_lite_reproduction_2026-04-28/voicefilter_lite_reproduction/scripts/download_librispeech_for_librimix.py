from __future__ import annotations

import argparse
import os
import tarfile
import urllib.request
from pathlib import Path


OPENSLR = "https://www.openslr.org/resources/12"
DEFAULT_SETS = ["train-clean-100", "dev-clean", "test-clean"]


def download(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] already downloaded: {dest}")
        return

    part = dest.with_suffix(dest.suffix + ".part")
    resume_from = part.stat().st_size if part.exists() else 0

    req = urllib.request.Request(url, headers={"User-Agent": "libri2mix-clean-generator/1.0"})
    if resume_from:
        req.add_header("Range", f"bytes={resume_from}-")

    print(f"[download] {url}")

    with urllib.request.urlopen(req) as response:
        if resume_from and getattr(response, "status", None) != 206:
            print("[info] server did not resume; restarting file")
            part.unlink(missing_ok=True)
            resume_from = 0

    req = urllib.request.Request(url, headers={"User-Agent": "libri2mix-clean-generator/1.0"})
    if resume_from:
        req.add_header("Range", f"bytes={resume_from}-")

    with urllib.request.urlopen(req) as response:
        total = int(response.headers.get("Content-Length", "0") or 0)
        if resume_from:
            total += resume_from

        try:
            from tqdm import tqdm

            pbar = tqdm(
                total=total if total else None,
                initial=resume_from,
                unit="B",
                unit_scale=True,
                desc=dest.name,
            )
        except Exception:
            pbar = None

        mode = "ab" if resume_from else "wb"

        with open(part, mode) as f:
            while True:
                block = response.read(chunk_size)
                if not block:
                    break
                f.write(block)
                if pbar is not None:
                    pbar.update(len(block))

        if pbar is not None:
            pbar.close()

    part.replace(dest)
    print(f"[ok] saved: {dest}")


def safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> None:
    dest_dir = dest_dir.resolve()

    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest_dir / member.name).resolve()
            if target != dest_dir and not str(target).startswith(str(dest_dir) + os.sep):
                raise RuntimeError(f"Unsafe archive member path: {member.name}")

        tar.extractall(dest_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data_librimix"))
    parser.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    parser.add_argument("--keep_archives", action="store_true")
    args = parser.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    archives = args.root / "archives"

    for subset in args.sets:
        subset_dir = args.root / "LibriSpeech" / subset

        if subset_dir.exists():
            print(f"[skip] already extracted: {subset_dir}")
            continue

        archive = archives / f"{subset}.tar.gz"

        download(f"{OPENSLR}/{subset}.tar.gz", archive)

        print(f"[extract] {archive}")
        safe_extract_tar_gz(archive, args.root)

        if not subset_dir.exists():
            raise RuntimeError(f"Expected folder was not created: {subset_dir}")

        if not args.keep_archives:
            archive.unlink(missing_ok=True)

    print("[done] LibriSpeech ready at:", args.root / "LibriSpeech")


if __name__ == "__main__":
    main()
