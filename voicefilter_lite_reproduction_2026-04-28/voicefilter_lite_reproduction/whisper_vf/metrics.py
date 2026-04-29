"""WER utilities."""

from __future__ import annotations

import re
from typing import Tuple

_TEXT_RE = re.compile(r"[^a-z' ]+")


def normalize_text(text: str) -> str:
    text = text.lower()
    text = _TEXT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def wer_stats(reference: str, hypothesis: str) -> Tuple[int, int]:
    r = normalize_text(reference).split()
    h = normalize_text(hypothesis).split()
    if not r:
        return len(h), 0
    prev = list(range(len(h) + 1))
    curr = [0] * (len(h) + 1)
    for i in range(1, len(r) + 1):
        curr[0] = i
        for j in range(1, len(h) + 1):
            sub = prev[j - 1] + (0 if r[i - 1] == h[j - 1] else 1)
            delete = prev[j] + 1
            insert = curr[j - 1] + 1
            curr[j] = min(sub, delete, insert)
        prev, curr = curr, prev
    return prev[-1], len(r)


def wer(reference: str, hypothesis: str) -> float:
    e, n = wer_stats(reference, hypothesis)
    return e / max(1, n)
