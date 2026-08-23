from datetime import datetime
from pathlib import Path

import pytest

from siftr.core.executor import execute
from siftr.core.undo import UndoFailed, undo_batch, undo_last
from siftr.models import ActionLogEntry, Plan, Proposal
from siftr.storage.journal import Journal


def _entry(batch_id: str, source: Path, destination: Path, reverted: bool = False) -> ActionLogEntry:
    return ActionLogEntry(
        source=source, destination=destination, timestamp=datetime.now(),
        batch_id=batch_id, reverted=reverted,
    )


def test_full_round_trip_through_the_real_executor(tmp_path: Path):
    source = tmp_path / "photo.jpg"
    source.write_text("image bytes")
    destination = tmp_path / "Images" / "photo.jpg"
    journal = Journal(tmp_path / "journal.jsonl")
    proposal = Proposal(
        source=source, destination=destination, category="Images/Photos",
        reason="test", confidence=1.0, approved=True,
    )
    plan = Plan(batch_id="batch-1", created_at=datetime.now(), proposals=[proposal])
    execute(plan, journal)
    assert destination.exists() and not source.exists()

    undo_batch(journal, "batch-1")

    assert source.read_text() == "image bytes"
    assert not destination.exists()


def test_undo_batch_is_idempotent_via_the_reverted_flag(tmp_path: Path):
    source = tmp_path / "photo.jpg"
    destination = tmp_path / "Images" / "photo.jpg"
    destination.parent.mkdir(parents=True)
    destination.write_text("image bytes")
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1", source, destination))

    undo_batch(journal, "batch-1")
    undo_batch(journal, "batch-1")  # must not raise or move anything twice

    assert source.read_text() == "image bytes"
    assert not destination.exists()


def test_phantom_entry_is_skipped_without_error(tmp_path: Path):
    # journaled (write-before-move) but the move itself never completed
    source = tmp_path / "photo.jpg"
    source.write_text("image bytes")
    destination = tmp_path / "Images" / "photo.jpg"  # never created
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1", source, destination))

    undo_batch(journal, "batch-1")  # must not raise

    assert source.read_text() == "image bytes"
    [entry] = journal.entries_for_batch("batch-1")
    assert entry.reverted is True


def test_raises_if_something_now_occupies_the_original_source_location(tmp_path: Path):
    source = tmp_path / "photo.jpg"
    source.write_text("a different file now lives here")
    destination = tmp_path / "Images" / "photo.jpg"
    destination.parent.mkdir(parents=True)
    destination.write_text("image bytes")
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1", source, destination))

    with pytest.raises(UndoFailed):
        undo_batch(journal, "batch-1")

    # refused before touching either file
    assert source.read_text() == "a different file now lives here"
    assert destination.read_text() == "image bytes"


def test_raises_if_file_is_missing_from_both_locations(tmp_path: Path):
    source = tmp_path / "photo.jpg"
    destination = tmp_path / "Images" / "photo.jpg"
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1", source, destination))

    with pytest.raises(UndoFailed):
        undo_batch(journal, "batch-1")


def test_one_entry_failing_does_not_block_reverting_the_rest_of_the_batch(tmp_path: Path):
    # regression test: a file deleted by hand after being organized must not
    # leave the rest of an otherwise-revertible batch stuck
    good_source = tmp_path / "good.jpg"
    good_destination = tmp_path / "Images" / "good.jpg"
    good_destination.parent.mkdir(parents=True)
    good_destination.write_text("still here")

    deleted_source = tmp_path / "deleted.jpg"
    deleted_destination = tmp_path / "Images" / "deleted.jpg"  # never created - "deleted" after the move

    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1", good_source, good_destination))
    journal.append(_entry("batch-1", deleted_source, deleted_destination))

    with pytest.raises(UndoFailed, match="1 of 2 file"):
        undo_batch(journal, "batch-1")

    # the good entry still got reverted despite the other one failing
    assert good_source.read_text() == "still here"
    assert not good_destination.exists()
    entries = {e.source: e for e in journal.entries_for_batch("batch-1")}
    assert entries[good_source].reverted is True
    assert entries[deleted_source].reverted is False


def test_a_second_undo_only_retries_the_entry_that_previously_failed(tmp_path: Path):
    good_source = tmp_path / "good.jpg"
    good_destination = tmp_path / "Images" / "good.jpg"
    good_destination.parent.mkdir(parents=True)
    good_destination.write_text("still here")

    deleted_source = tmp_path / "deleted.jpg"
    deleted_destination = tmp_path / "Images" / "deleted.jpg"

    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1", good_source, good_destination))
    journal.append(_entry("batch-1", deleted_source, deleted_destination))

    with pytest.raises(UndoFailed):
        undo_batch(journal, "batch-1")

    # the file reappears at its destination (e.g. restored from a backup) -
    # a second undo attempt must not re-move the already-reverted good entry
    deleted_destination.write_text("restored")
    undo_batch(journal, "batch-1")  # must not raise now

    assert not good_destination.exists()  # untouched by the second call
    assert deleted_source.read_text() == "restored"


def test_undo_batch_raises_for_an_unknown_batch_id(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")

    with pytest.raises(UndoFailed):
        undo_batch(journal, "no-such-batch")


def test_undo_last_reverts_the_most_recently_appended_batch(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    old_source = tmp_path / "old.jpg"
    old_destination = tmp_path / "Images" / "old.jpg"
    old_destination.parent.mkdir(parents=True)
    old_destination.write_text("old")
    journal.append(_entry("batch-old", old_source, old_destination))

    new_source = tmp_path / "new.jpg"
    new_destination = tmp_path / "Images" / "new.jpg"
    new_destination.write_text("new")
    journal.append(_entry("batch-new", new_source, new_destination))

    undo_last(journal)

    assert new_source.read_text() == "new"      # reverted
    assert not old_source.exists()               # untouched, still at destination
    assert old_destination.exists()


def test_undo_last_raises_on_an_empty_journal(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")

    with pytest.raises(UndoFailed):
        undo_last(journal)
