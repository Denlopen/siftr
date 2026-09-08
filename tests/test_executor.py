from datetime import datetime
from pathlib import Path

import pytest

from siftr.core import executor
from siftr.core.executor import DestinationExists, MoveFailed, execute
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

    report = execute(_plan(proposal), journal)

    # refused before touching either file, and reported back rather than raised
    assert source.read_text() == "new"
    assert destination.read_text() == "something already lives here"
    assert len(report.failures) == 1
    failed_proposal, error = report.failures[0]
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

    report = execute(_plan(colliding_proposal, clear_proposal), journal)

    assert [p for p, _ in report.failures] == [colliding_proposal]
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
    proposal = _proposal(source, destination)

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(executor.shutil, "move", _boom)

    report = execute(_plan(proposal), journal)

    # reported back rather than raised, same as a destination collision
    assert [p for p, _ in report.failures] == [proposal]
    assert isinstance(report.failures[0][1], MoveFailed)
    # the move never actually happened...
    assert source.exists()
    assert not destination.exists()
    # ...but the journal already recorded intent to do it. A phantom entry
    # like this is safely detectable (source exists, destination doesn't)
    # and skippable by undo.py later - the alternative (move succeeds,
    # then journaling fails) would be an unrecoverable, unrecorded move.
    assert journal.last_batch_id() == "batch-1"


def test_a_failed_move_does_not_prevent_other_approved_proposals_from_moving(tmp_path: Path):
    # The regression this exists for: execute() used to catch only
    # DestinationExists, so any other OSError (no permission on the
    # destination dir, a cross-device rename, a full disk) escaped the loop
    # and silently abandoned every remaining approved proposal in an
    # already-approved batch.
    unwritable_parent = tmp_path / "locked"
    unwritable_parent.mkdir()
    failing_source = tmp_path / "a.jpg"
    failing_source.write_text("a")

    clear_source = tmp_path / "b.jpg"
    clear_source.write_text("b")
    clear_destination = tmp_path / "Images" / "b.jpg"

    journal = Journal(tmp_path / "journal.jsonl")
    failing_proposal = _proposal(failing_source, unwritable_parent / "sub" / "a.jpg")
    clear_proposal = _proposal(clear_source, clear_destination)

    unwritable_parent.chmod(0o555)  # mkdir of "sub" underneath will fail
    try:
        report = execute(_plan(failing_proposal, clear_proposal), journal)
    finally:
        unwritable_parent.chmod(0o755)

    assert [p for p, _ in report.failures] == [failing_proposal]
    assert isinstance(report.failures[0][1], MoveFailed)
    assert failing_source.read_text() == "a"  # left where it was
    assert not clear_source.exists()
    assert clear_destination.read_text() == "b"  # still moved despite the earlier failure


# --- reported counts ---------------------------------------------------------


def test_report_lists_only_the_files_that_actually_moved(tmp_path: Path):
    source = tmp_path / "photo.jpg"
    source.write_text("image bytes")
    proposal = _proposal(source, tmp_path / "Images" / "photo.jpg")
    journal = Journal(tmp_path / "journal.jsonl")

    report = execute(_plan(proposal), journal)

    assert report.moved == [proposal]
    assert report.failures == []


def test_an_approved_file_that_vanished_is_not_counted_as_moved(tmp_path: Path):
    # The regression this exists for: both interfaces printed "moved N
    # file(s)" derived from (approved - failed), and a vanished source is
    # neither - it's skipped silently and on purpose, so it was being
    # counted as a successful move that never happened.
    gone = _proposal(tmp_path / "never_existed.jpg", tmp_path / "Images" / "never_existed.jpg")
    real_source = tmp_path / "real.jpg"
    real_source.write_text("bytes")
    real = _proposal(real_source, tmp_path / "Images" / "real.jpg")
    journal = Journal(tmp_path / "journal.jsonl")

    report = execute(_plan(gone, real), journal)

    assert report.moved == [real]
    assert report.failures == []
