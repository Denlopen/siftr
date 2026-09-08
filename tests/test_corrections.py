from datetime import datetime
from pathlib import Path

from siftr.models import Correction
from siftr.storage.corrections import CorrectionLog


def _correction(original: str, corrected: str, snippet: str | None = "some content") -> Correction:
    return Correction(
        original_category=original,
        corrected_category=corrected,
        content_snippet=snippet,
        timestamp=datetime.now(),
    )


def test_append_then_read_round_trips_all_fields(tmp_path: Path):
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    correction = _correction("University/Lecture Materials", "University/Coursework")

    log.append(correction)

    [read_back] = log.all()
    assert read_back.original_category == correction.original_category
    assert read_back.corrected_category == correction.corrected_category
    assert read_back.content_snippet == correction.content_snippet
    assert read_back.timestamp.replace(microsecond=0) == correction.timestamp.replace(microsecond=0)


def test_all_is_empty_for_a_log_that_was_never_written(tmp_path: Path):
    log = CorrectionLog(tmp_path / "corrections.jsonl")

    assert log.all() == []


def test_append_creates_missing_parent_directories(tmp_path: Path):
    log = CorrectionLog(tmp_path / "nested" / "dirs" / "corrections.jsonl")

    log.append(_correction("A", "B"))

    assert log.path.exists()


def test_content_snippet_can_round_trip_as_none(tmp_path: Path):
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    log.append(_correction("A", "B", snippet=None))

    [read_back] = log.all()

    assert read_back.content_snippet is None


def test_summarize_counts_recurring_pairs(tmp_path: Path):
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    log.append(_correction("University/Lecture Materials", "University/Coursework"))
    log.append(_correction("University/Lecture Materials", "University/Coursework"))
    log.append(_correction("Documents/Forms", "Documents/Invoices"))

    summary = log.summarize()

    pair, count, _ = summary[0]
    assert (pair, count) == (("University/Lecture Materials", "University/Coursework"), 2)
    assert any(p == ("Documents/Forms", "Documents/Invoices") and c == 1 for p, c, _ in summary)


def test_summarize_is_empty_for_a_log_that_was_never_written(tmp_path: Path):
    log = CorrectionLog(tmp_path / "corrections.jsonl")

    assert log.summarize() == []


def test_summarize_includes_the_most_recent_snippet_for_each_pair(tmp_path: Path):
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    log.append(_correction("A", "B", snippet="first example"))
    log.append(_correction("A", "B", snippet="second example"))

    [(_, _, snippet)] = log.summarize()

    assert snippet == "second example"


def test_summarize_snippet_is_none_when_the_correction_had_no_content(tmp_path: Path):
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    log.append(_correction("A", "B", snippet=None))

    [(_, _, snippet)] = log.summarize()

    assert snippet is None


def test_a_truncated_line_does_not_make_the_log_unreadable(tmp_path: Path):
    # `siftr corrections` and /api/corrections both read this whole file,
    # and a crash partway through an append used to leave a damaged final
    # line that took both of them down permanently.
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    log.append(_correction("Documents/Invoices", "Documents/Contracts"))
    with log.path.open("a", encoding="utf-8") as f:
        f.write('{"original_categ')

    assert len(log.all()) == 1
    assert log.summarize() == [(("Documents/Invoices", "Documents/Contracts"), 1, "some content")]
