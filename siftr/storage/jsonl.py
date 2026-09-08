"""Append-only JSONL with the durability every store in this package needs.

Five stores here keep append-only JSONL on disk - the journal, the two
caches, the correction log, the dismissal log - and each had grown its own
copy of the same mechanics. That duplication billed us directly: the
skip-a-damaged-line fix had to be written three separate times, compaction
twice, and the two stores nobody got around to were still crashing on a
truncated line long after the others were fixed.

Only the *mechanics* live here. The five stores have genuinely different
semantics - the journal marks entries reverted, the caches are keyed
last-write-wins, the logs are pure history - and those stay where they
belong. This is the answer to "how do we write a line and survive a
crash", nothing more.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TypeVar

from siftr.atomic import atomic_write_text

_log = logging.getLogger(__name__)

T = TypeVar("T")

# An append-only log needs no compaction until the same keys have been
# rewritten enough times that most of the file is superseded lines. Both
# numbers are floors, not tuning knobs: below _COMPACT_MIN_LINES the file
# is small enough that rewriting it saves nothing worth the risk, and the
# ratio means a store is only rewritten once it's at least half dead
# weight. Chiefly for the extraction cache, whose rows carry base64 page
# images and are re-appended in full whenever a file's mtime changes.
_COMPACT_MIN_LINES = 1000
_COMPACT_STALE_RATIO = 2


class JsonlStore:
    """One JSON object per line, appended durably, read forgivingly."""

    def __init__(self, path: Path):
        self.path = path
        self._line_count = 0

    @property
    def line_count(self) -> int:
        """Non-blank lines on disk as of the last read or write - what
        compaction needs to know to tell a healthy store from one that's
        mostly superseded rows."""
        return self._line_count

    def append(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())  # survive a crash, not just an exception
        self._line_count += 1

    def read_all(self) -> list[dict]:
        """Every readable row, skipping any line that isn't parseable.

        A crash partway through append() leaves a truncated final line, and
        raising on it used to take down every reader of that file - for the
        journal that meant undo was permanently dead, and for the dismissal
        log it meant every single run and scan was, since dismissed_keys()
        is consulted before anything else happens.

        Damaged lines are warned about, never swallowed silently, and never
        repaired in place: rewriting a file to drop bytes we couldn't parse
        is exactly how a recoverable problem becomes an unrecoverable one.
        """
        if not self.path.exists():
            self._line_count = 0
            return []

        rows: list[dict] = []
        lines_read = 0
        with self.path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                lines_read += 1
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    self._warn_unreadable(line_number)
        self._line_count = lines_read
        return rows

    def decode_all(self, decode: Callable[[dict], T]) -> list[T]:
        """read_all, plus mapping each row to its real type - skipping rows
        that parse as JSON but don't carry what the type needs (an older
        format, a hand-edited file, a row truncated on a field boundary
        rather than mid-token)."""
        decoded: list[T] = []
        for line_number, row in enumerate(self.read_all(), start=1):
            try:
                decoded.append(decode(row))
            except (KeyError, TypeError, ValueError):
                self._warn_unreadable(line_number)
        return decoded

    def rewrite(self, rows: Iterable[dict]) -> None:
        """Replace the file wholesale, atomically (see siftr/atomic.py).

        The plain open("w") this replaces truncated the real file first, so
        a crash anywhere in the write left a half-written store and no way
        back - unacceptable for the journal, which is the only reason undo
        works at all.
        """
        materialized = list(rows)
        atomic_write_text(self.path, "".join(json.dumps(row) + "\n" for row in materialized))
        self._line_count = len(materialized)

    def _warn_unreadable(self, line_number: int) -> None:
        _log.warning(
            "skipping unreadable entry at %s line %d - the rest of the file is still usable",
            self.path,
            line_number,
        )


class KeyedJsonlStore(JsonlStore):
    """A JsonlStore read back as a dict: last write for a key wins.

    Used by the two caches, which append a fresh row per lookup miss and
    care only about the newest row per key. Locked because planner.py
    classifies concurrently, so two threads can append at the same instant
    - without it they'd interleave partial lines and corrupt the file, not
    merely race over which value survives.
    """

    def __init__(self, path: Path):
        super().__init__(path)
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}
        for row in self.read_all():
            key = row.get("key")
            if isinstance(key, str):
                self._entries[key] = row
        self._maybe_compact()

    def get(self, key: str) -> dict | None:
        with self._lock:
            return self._entries.get(key)

    def put(self, key: str, row: dict) -> None:
        with self._lock:
            self._entries[key] = row
            self.append(row)

    def compact(self) -> None:
        """Rewrite with only the surviving row per key.

        Append-only with last-write-wins means a key rewritten a hundred
        times leaves ninety-nine dead rows behind it, and nothing ever
        removed them - the file only ever grew.
        """
        with self._lock:
            self.rewrite(self._entries.values())

    def _maybe_compact(self) -> None:
        if self.line_count < _COMPACT_MIN_LINES:
            return
        if self.line_count < _COMPACT_STALE_RATIO * max(len(self._entries), 1):
            return
        self.compact()
