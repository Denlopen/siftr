from datetime import datetime
from pathlib import Path

from siftr.models import DismissedFile
from siftr.storage.dismissed import DismissalLog


def _dismissal(key: str = "somekey", source_name: str = "file.png", category: str = "Images/Photos") -> DismissedFile:
    return DismissedFile(key=key, source_name=source_name, category=category, timestamp=datetime.now())


def test_append_then_read_round_trips_all_fields(tmp_path: Path):
    log = DismissalLog(tmp_path / "dismissed.jsonl")
    dismissal = _dismissal()

    log.append(dismissal)

    [read_back] = log.all()
    assert read_back.key == dismissal.key
    assert read_back.source_name == dismissal.source_name
    assert read_back.category == dismissal.category
    assert read_back.timestamp.replace(microsecond=0) == dismissal.timestamp.replace(microsecond=0)


def test_all_is_empty_for_a_log_that_was_never_written(tmp_path: Path):
    log = DismissalLog(tmp_path / "dismissed.jsonl")

    assert log.all() == []


def test_append_creates_missing_parent_directories(tmp_path: Path):
    log = DismissalLog(tmp_path / "nested" / "dirs" / "dismissed.jsonl")

    log.append(_dismissal())

    assert log.path.exists()


def test_dismissed_keys_returns_the_set_of_all_recorded_keys(tmp_path: Path):
    log = DismissalLog(tmp_path / "dismissed.jsonl")
    log.append(_dismissal(key="key-a"))
    log.append(_dismissal(key="key-b"))

    assert log.dismissed_keys() == {"key-a", "key-b"}


def test_dismissed_keys_dedupes_a_key_recorded_more_than_once(tmp_path: Path):
    log = DismissalLog(tmp_path / "dismissed.jsonl")
    log.append(_dismissal(key="key-a"))
    log.append(_dismissal(key="key-a"))

    assert log.dismissed_keys() == {"key-a"}


def test_dismissed_keys_is_empty_for_a_log_that_was_never_written(tmp_path: Path):
    log = DismissalLog(tmp_path / "dismissed.jsonl")

    assert log.dismissed_keys() == set()
