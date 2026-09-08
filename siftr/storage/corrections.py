"""Append-only log of user corrections to the model's proposed category.

Purely observational: nothing here is ever read back into classification
automatically. `siftr corrections` just counts how often each
(original -> corrected) pair recurs, the same "does this keep happening"
signal a human would notice re-reading their own past corrections - so the
human can decide whether it's worth tightening a taxonomy hint, the same
way every other model-facing decision in this project stays human-reviewed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from siftr.models import Correction
from siftr.storage.jsonl import JsonlStore


class CorrectionLog:
    def __init__(self, path: Path):
        self._store = JsonlStore(path)

    @property
    def path(self) -> Path:
        return self._store.path

    def append(self, correction: Correction) -> None:
        self._store.append(_to_json(correction))

    def all(self) -> list[Correction]:
        return self._store.decode_all(_from_json)

    def summarize(self) -> list[tuple[tuple[str, str], int, str | None]]:
        """(original_category, corrected_category) pairs with counts (most
        frequent first) plus the most recent content_snippet seen for that
        pair - just enough context to see *what kind* of file keeps getting
        miscategorized without digging through the raw log by hand."""
        all_corrections = self.all()
        counts = Counter((c.original_category, c.corrected_category) for c in all_corrections)

        latest_snippet: dict[tuple[str, str], str | None] = {}
        for c in all_corrections:  # appended in chronological order - last write wins
            latest_snippet[(c.original_category, c.corrected_category)] = c.content_snippet

        return [(pair, count, latest_snippet[pair]) for pair, count in counts.most_common()]


def _to_json(correction: Correction) -> dict:
    data = asdict(correction)
    data["timestamp"] = correction.timestamp.isoformat()
    return data


def _from_json(data: dict) -> Correction:
    return Correction(
        original_category=data["original_category"],
        corrected_category=data["corrected_category"],
        content_snippet=data["content_snippet"],
        timestamp=datetime.fromisoformat(data["timestamp"]),
    )
