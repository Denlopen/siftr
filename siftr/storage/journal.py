"""Append-only log of executed moves, the source of truth for undo."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from siftr.models import ActionLogEntry, BatchSummary


class Journal:
    def __init__(self, path: Path):
        self.path = path

    def append(self, entry: ActionLogEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_to_json(entry)) + "\n")
            f.flush()
            os.fsync(f.fileno())  # survive a crash, not just an exception

    def entries_for_batch(self, batch_id: str) -> list[ActionLogEntry]:
        return [entry for entry in self._read_all() if entry.batch_id == batch_id]

    def last_batch_id(self) -> str | None:
        entries = self._read_all()
        return entries[-1].batch_id if entries else None

    def list_batches(self) -> list[BatchSummary]:
        """Newest batch first, so `siftr undo --list` reads top-to-bottom in
        the order you'd actually want to scan it - most recent run first."""
        by_batch: dict[str, list[ActionLogEntry]] = {}
        order: list[str] = []  # first-seen order == append order == chronological
        for entry in self._read_all():
            if entry.batch_id not in by_batch:
                by_batch[entry.batch_id] = []
                order.append(entry.batch_id)
            by_batch[entry.batch_id].append(entry)

        summaries = [
            BatchSummary(
                batch_id=batch_id,
                timestamp=by_batch[batch_id][0].timestamp,
                file_count=len(by_batch[batch_id]),
                reverted_count=sum(1 for e in by_batch[batch_id] if e.reverted),
            )
            for batch_id in order
        ]
        return list(reversed(summaries))

    def mark_entry_reverted(self, entry: ActionLogEntry) -> None:
        """The one deliberate exception to append-only: undo.py needs to
        record that a specific entry has been reverted so a second undo
        run on the same batch doesn't try to move the file back again.
        Safe to rewrite the whole file for this - it only happens on an
        explicit undo, which is rare compared to appends, and there's no
        concurrent writer to race against in a single-user CLI tool."""
        updated = []
        already_flipped = False
        for stored in self._read_all():
            if not already_flipped and not stored.reverted and _same_move(stored, entry):
                updated.append(replace(stored, reverted=True))
                already_flipped = True
            else:
                updated.append(stored)
        self._rewrite(updated)

    def _read_all(self) -> list[ActionLogEntry]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as f:
            return [_from_json(json.loads(line)) for line in f if line.strip()]

    def _rewrite(self, entries: list[ActionLogEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(_to_json(entry)) + "\n")
            f.flush()
            os.fsync(f.fileno())


def _same_move(a: ActionLogEntry, b: ActionLogEntry) -> bool:
    return (a.source, a.destination, a.batch_id, a.timestamp) == (b.source, b.destination, b.batch_id, b.timestamp)


def _to_json(entry: ActionLogEntry) -> dict:
    data = asdict(entry)
    data["source"] = str(entry.source)
    data["destination"] = str(entry.destination)
    data["timestamp"] = entry.timestamp.isoformat()
    return data


def _from_json(data: dict) -> ActionLogEntry:
    return ActionLogEntry(
        source=Path(data["source"]),
        destination=Path(data["destination"]),
        timestamp=datetime.fromisoformat(data["timestamp"]),
        batch_id=data["batch_id"],
        reverted=data["reverted"],
    )
