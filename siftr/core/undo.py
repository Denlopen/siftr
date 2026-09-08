"""Reverse executed moves by replaying journal entries backwards.

Each entry is reverted based on live filesystem state, not blind trust in
the recorded 'reverted' flag - an entry can be a phantom (journaled but the
move never actually completed, see executor.py's write-before-move
ordering) or already reverted by a previous run, and both must be safe to
encounter again without raising.
"""

from __future__ import annotations

import shutil

from siftr.models import ActionLogEntry
from siftr.storage.journal import Journal


class UndoFailed(Exception):
    """Raised when a journal entry can't be safely reverted automatically."""


def undo_batch(journal: Journal, batch_id: str) -> None:
    entries = journal.entries_for_batch(batch_id)
    if not entries:
        raise UndoFailed(f"no journal entries found for batch {batch_id!r}")

    # One entry failing (e.g. you deleted that one organized file by hand)
    # must not block reverting the rest of the batch - each entry was
    # independently moved and is independently safe to revert, the same
    # reasoning executor.execute() already applies to a single destination
    # collision during a run. Collect failures and keep going, then report
    # all of them together at the end instead of stopping at the first one.
    failures: list[UndoFailed] = []
    reverted: list[ActionLogEntry] = []
    for entry in entries:
        if entry.reverted:
            continue
        try:
            _revert_one(entry)
        except UndoFailed as e:
            failures.append(e)
            continue
        reverted.append(entry)

    # One rewrite for the whole batch rather than one per file - see
    # Journal.mark_entries_reverted for why deferring the marks until every
    # revert has been attempted is safe.
    journal.mark_entries_reverted(reverted)

    if failures:
        detail = "; ".join(str(e) for e in failures)
        raise UndoFailed(
            f"{len(failures)} of {len(entries)} file(s) in batch {batch_id!r} could not be reverted "
            f"(the rest were successfully reverted): {detail}"
        )


def undo_last(journal: Journal) -> None:
    batch_id = journal.last_batch_id()
    if batch_id is None:
        raise UndoFailed("journal is empty - nothing to undo")
    undo_batch(journal, batch_id)


def _revert_one(entry: ActionLogEntry) -> None:
    destination_present = entry.destination.exists()
    source_present = entry.source.exists()

    if not destination_present and source_present:
        # Already back where it started: either this entry is a phantom
        # (the move was journaled but never completed) or a previous undo
        # run already reverted it. Either way, nothing left to do.
        return

    if destination_present and not source_present:
        shutil.move(str(entry.destination), str(entry.source))
        return

    if destination_present and source_present:
        raise UndoFailed(
            f"cannot undo {entry.destination} -> {entry.source}: "
            f"something already exists at {entry.source}, refusing to overwrite it"
        )

    raise UndoFailed(
        f"cannot undo {entry.destination} -> {entry.source}: "
        f"the file isn't at either location anymore"
    )
