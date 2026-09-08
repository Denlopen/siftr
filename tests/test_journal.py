from datetime import datetime
from pathlib import Path

from siftr.models import ActionLogEntry
from siftr.storage.journal import Journal


def _entry(batch_id: str, name: str = "file.txt") -> ActionLogEntry:
    return ActionLogEntry(
        source=Path(f"/watched/{name}"),
        destination=Path(f"/watched/Sorted/{name}"),
        timestamp=datetime.now(),
        batch_id=batch_id,
    )


def test_append_then_read_round_trips_all_fields(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    entry = _entry("batch-1")

    journal.append(entry)

    [read_back] = journal.entries_for_batch("batch-1")
    assert read_back.source == entry.source
    assert read_back.destination == entry.destination
    assert read_back.batch_id == entry.batch_id
    assert read_back.reverted is False
    # round-tripped through isoformat - compare at second precision
    assert read_back.timestamp.replace(microsecond=0) == entry.timestamp.replace(microsecond=0)


def test_entries_for_batch_filters_out_other_batches(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1", "a.txt"))
    journal.append(_entry("batch-2", "b.txt"))
    journal.append(_entry("batch-1", "c.txt"))

    entries = journal.entries_for_batch("batch-1")

    assert {e.source.name for e in entries} == {"a.txt", "c.txt"}


def test_last_batch_id_returns_the_most_recently_appended_batch(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1"))
    journal.append(_entry("batch-2"))

    assert journal.last_batch_id() == "batch-2"


def test_last_batch_id_is_none_for_a_journal_that_was_never_written(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")

    assert journal.last_batch_id() is None


def test_append_creates_missing_parent_directories(tmp_path: Path):
    journal = Journal(tmp_path / "nested" / "dirs" / "journal.jsonl")

    journal.append(_entry("batch-1"))

    assert journal.path.exists()


def test_mark_entry_reverted_flips_only_the_matching_entry(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    entry_a = _entry("batch-1", "a.txt")
    entry_b = _entry("batch-1", "b.txt")
    journal.append(entry_a)
    journal.append(entry_b)

    journal.mark_entry_reverted(entry_a)

    entries = {e.source.name: e for e in journal.entries_for_batch("batch-1")}
    assert entries["a.txt"].reverted is True
    assert entries["b.txt"].reverted is False


def test_mark_entry_reverted_is_durable_across_a_fresh_journal_instance(tmp_path: Path):
    path = tmp_path / "journal.jsonl"
    entry = _entry("batch-1")
    Journal(path).append(entry)

    Journal(path).mark_entry_reverted(entry)

    [read_back] = Journal(path).entries_for_batch("batch-1")
    assert read_back.reverted is True


# --- list_batches (siftr undo --list) ---------------------------------------


def test_list_batches_is_empty_for_a_journal_that_was_never_written(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")

    assert journal.list_batches() == []


def test_list_batches_returns_newest_first(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1"))
    journal.append(_entry("batch-2"))

    batches = journal.list_batches()

    assert [b.batch_id for b in batches] == ["batch-2", "batch-1"]


def test_list_batches_counts_files_per_batch(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(_entry("batch-1", "a.txt"))
    journal.append(_entry("batch-1", "b.txt"))
    journal.append(_entry("batch-2", "c.txt"))

    batches = {b.batch_id: b for b in journal.list_batches()}

    assert batches["batch-1"].file_count == 2
    assert batches["batch-2"].file_count == 1


def test_list_batches_reports_reverted_count(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    entry_a = _entry("batch-1", "a.txt")
    entry_b = _entry("batch-1", "b.txt")
    journal.append(entry_a)
    journal.append(entry_b)
    journal.mark_entry_reverted(entry_a)

    [batch] = journal.list_batches()

    assert batch.file_count == 2
    assert batch.reverted_count == 1


def test_list_batches_uses_the_batchs_first_entry_timestamp(tmp_path: Path):
    journal = Journal(tmp_path / "journal.jsonl")
    entry = _entry("batch-1")
    journal.append(entry)

    [batch] = journal.list_batches()

    assert batch.timestamp.replace(microsecond=0) == entry.timestamp.replace(microsecond=0)


# --- resilience --------------------------------------------------------------


def test_a_truncated_final_line_does_not_make_the_whole_journal_unreadable(tmp_path: Path):
    # The regression this exists for: a crash partway through append()
    # leaves a half-written last line, and json.loads() raising on it used
    # to take down every reader - undo, undo --list, and the web history
    # panel - permanently, over one bad line in an otherwise good file.
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    journal.append(_entry("batch-1", "kept.txt"))
    with path.open("a", encoding="utf-8") as f:
        f.write('{"source": "/watched/half', )  # interrupted mid-write

    assert [e.batch_id for e in journal.entries_for_batch("batch-1")] == ["batch-1"]
    assert journal.last_batch_id() == "batch-1"
    assert [b.batch_id for b in journal.list_batches()] == ["batch-1"]


def test_a_damaged_line_is_skipped_but_left_on_disk(tmp_path: Path):
    # Never repair in place: rewriting the journal to drop the bad bytes is
    # how a recoverable problem becomes an unrecoverable one.
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    journal.append(_entry("batch-1"))
    with path.open("a", encoding="utf-8") as f:
        f.write("not json at all\n")

    journal.list_batches()

    assert "not json at all" in path.read_text()


def test_a_line_missing_required_fields_is_skipped_not_raised(tmp_path: Path):
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    journal.append(_entry("batch-1"))
    with path.open("a", encoding="utf-8") as f:
        f.write('{"source": "/watched/x"}\n')  # valid JSON, missing everything else

    assert len(journal.entries_for_batch("batch-1")) == 1


def test_rewrite_leaves_no_temp_file_behind(tmp_path: Path):
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    entry = _entry("batch-1")
    journal.append(entry)

    journal.mark_entry_reverted(entry)

    assert [p.name for p in tmp_path.iterdir()] == ["journal.jsonl"]
