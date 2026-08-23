from datetime import datetime
from pathlib import Path

import pytest

from siftr.core import executor
from siftr.core.executor import DestinationExists, execute
from siftr.models import Plan, Proposal
from siftr.storage.journal import Journal


def _proposal(source: Path, destination: Path, approved: bool | None = True) -> Proposal:
    return Proposal(
        source=source,
        destination=destination,
        category="Images/Photos",
        reason="test",
        confidence=1.0,
        approved=approved,
    )


def _plan(*proposals: Proposal) -> Plan:
    return Plan(batch_id="batch-1", created_at=datetime.now(), proposals=list(proposals))


def test_moves_an_approved_proposal_and_creates_destination_dir(tmp_path: Path):
    source = tmp_path / "photo.jpg"
    source.write_text("image bytes")
    destination = tmp_path / "Images" / "Photos" / "photo.jpg"
    journal = Journal(tmp_path / "journal.jsonl")

    execute(_plan(_proposal(source, destination)), journal)

    assert not source.exists()
    assert destination.read_text() == "image bytes"


@pytest.mark.parametrize("approved", [None, False])
def test_unapproved_proposals_are_never_touched(tmp_path: Path, approved):
    source = tmp_path / "photo.jpg"
    source.write_text("image bytes")
    destination = tmp_path / "Images" / "photo.jpg"
    journal = Journal(tmp_path / "journal.jsonl")

    execute(_plan(_proposal(source, destination, approved=approved)), journal)

    assert source.exists()
    assert not destination.exists()
    assert journal.last_batch_id() is None


def test_missing_source_at_execute_time_is_skipped_without_error(tmp_path: Path):
    source = tmp_path / "already_gone.jpg"  # never created
    destination = tmp_path / "Images" / "already_gone.jpg"
    journal = Journal(tmp_path / "journal.jsonl")

    execute(_plan(_proposal(source, destination)), journal)  # must not raise

    assert journal.last_batch_id() is None


def test_destination_that_appeared_since_planning_is_refused(tmp_path: Path):
    source = tmp_path / "photo.jpg"
    source.write_text("new")
    destination = tmp_path / "Images" / "photo.jpg"
    destination.parent.mkdir(parents=True)
    destination.write_text("something already lives here")
    journal = Journal(tmp_path / "journal.jsonl")
    proposal = _proposal(source, destination)

    failures = execute(_plan(proposal), journal)

    # refused before touching either file, and reported back rather than raised
    assert source.read_text() == "new"
    assert destination.read_text() == "something already lives here"
    assert len(failures) == 1
    failed_proposal, error = failures[0]
    assert failed_proposal is proposal
    assert isinstance(error, DestinationExists)


def test_a_collision_does_not_prevent_other_approved_proposals_from_moving(tmp_path: Path):
    colliding_source = tmp_path / "a.jpg"
    colliding_source.write_text("a")
    colliding_destination = tmp_path / "Images" / "a.jpg"
    colliding_destination.parent.mkdir(parents=True)
    colliding_destination.write_text("something already lives here")

    clear_source = tmp_path / "b.jpg"
    clear_source.write_text("b")
    clear_destination = tmp_path / "Images" / "b.jpg"

    journal = Journal(tmp_path / "journal.jsonl")
    colliding_proposal = _proposal(colliding_source, colliding_destination)
    clear_proposal = _proposal(clear_source, clear_destination)

    failures = execute(_plan(colliding_proposal, clear_proposal), journal)

    assert [p for p, _ in failures] == [colliding_proposal]
    assert colliding_source.read_text() == "a"  # left alone
    assert not clear_source.exists()
    assert clear_destination.read_text() == "b"  # still moved despite the earlier collision


def test_edited_destination_is_used_instead_of_the_original(tmp_path: Path):
    source = tmp_path / "photo.jpg"
    source.write_text("image bytes")
    original_destination = tmp_path / "Images" / "photo.jpg"
    user_chosen_destination = tmp_path / "Images" / "renamed.jpg"
    proposal = _proposal(source, original_destination)
    proposal.edited_destination = user_chosen_destination
    journal = Journal(tmp_path / "journal.jsonl")

    execute(_plan(proposal), journal)

    assert not original_destination.exists()
    assert user_chosen_destination.read_text() == "image bytes"


def test_journal_entry_is_written_before_the_move_is_attempted(tmp_path: Path, monkeypatch):
    source = tmp_path / "photo.jpg"
    source.write_text("image bytes")
    destination = tmp_path / "Images" / "photo.jpg"
    journal = Journal(tmp_path / "journal.jsonl")

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(executor.shutil, "move", _boom)

    with pytest.raises(OSError):
        execute(_plan(_proposal(source, destination)), journal)

    # the move never actually happened...
    assert source.exists()
    assert not destination.exists()
    # ...but the journal already recorded intent to do it. A phantom entry
    # like this is safely detectable (source exists, destination doesn't)
    # and skippable by undo.py later - the alternative (move succeeds,
    # then journaling fails) would be an unrecoverable, unrecorded move.
    assert journal.last_batch_id() == "batch-1"
