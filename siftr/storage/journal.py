"""Append-only log of executed moves, the source of truth for undo."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from siftr.models import ActionLogEntry, BatchSummary
from siftr.storage.jsonl import JsonlStore


class Journal:
    """The source of truth for undo. Durability comes from JsonlStore (see
    storage/jsonl.py) - appended with an fsync, read skipping any line a
    crash left damaged, rewritten atomically. Everything below is the
    journal's own semantics: batches, and the reverted flag."""

    def __init__(self, path: Path):
        self._store = JsonlStore(path)

    @property
    def path(self) -> Path:
        return self._store.path

    def append(self, entry: ActionLogEntry) -> None:
        self._store.append(_to_json(entry))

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
        run on the same batch doesn't try to move the file back again."""
        self.mark_entries_reverted([entry])

    def mark_entries_reverted(self, entries: list[ActionLogEntry]) -> None:
        """Mark a whole batch in one rewrite.

        Undoing used to call mark_entry_reverted per file, and each call
        read and rewrote the entire journal - so reverting an N-file batch
        did N full passes over a file that only grows, for no reason beyond
        the loop being written one entry at a time.

        Batching moves the marks after every revert rather than between
        them, which is safe because undo._revert_one is already idempotent:
        a crash before this rewrite leaves the files back at their sources
        with the entries still unmarked, and re-running undo sees the
        destination gone, the source present, and returns without touching
        anything.
        """
        if not entries:
            return

        remaining = list(entries)
        updated = []
        for stored in self._read_all():
            match = None
            if not stored.reverted:
                match = next((e for e in remaining if _same_move(stored, e)), None)
            if match is None:
                updated.append(stored)
            else:
                remaining.remove(match)
                updated.append(replace(stored, reverted=True))
        self._rewrite(updated)

    def _read_all(self) -> list[ActionLogEntry]:
        return self._store.decode_all(_from_json)

    def _rewrite(self, entries: list[ActionLogEntry]) -> None:
        self._store.rewrite(_to_json(entry) for entry in entries)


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
