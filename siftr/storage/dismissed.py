"""Append-only log of files the user explicitly rejected [n]o during
review, so `siftr run` doesn't keep re-proposing the exact same file every
single run.

Keyed the same content-identity way extraction_cache.py keys a file (name +
extension + size + mtime, not absolute path) so a dismissal survives being
scanned again from the same location, or from a different watch_dir
entirely. Deliberately does NOT expire on a taxonomy or prompt change -
"I don't want this file organized" is a statement about the file, not
about how confidently it was (mis)classified, so it should keep holding
until you explicitly ask to see rejected files again with the CLI's
--include-rejected flag.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from siftr.models import DismissedFile
from siftr.storage.jsonl import JsonlStore


class DismissalLog:
    def __init__(self, path: Path):
        self._store = JsonlStore(path)

    @property
    def path(self) -> Path:
        return self._store.path

    def append(self, dismissal: DismissedFile) -> None:
        self._store.append(_to_json(dismissal))

    def all(self) -> list[DismissedFile]:
        return self._store.decode_all(_from_json)

    def dismissed_keys(self) -> set[str]:
        return {d.key for d in self.all()}


def _to_json(dismissal: DismissedFile) -> dict:
    data = asdict(dismissal)
    data["timestamp"] = dismissal.timestamp.isoformat()
    return data


def _from_json(data: dict) -> DismissedFile:
    return DismissedFile(
        key=data["key"],
        source_name=data["source_name"],
        category=data["category"],
        timestamp=datetime.fromisoformat(data["timestamp"]),
    )
