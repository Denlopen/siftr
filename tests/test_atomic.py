import os
import threading
from pathlib import Path

import pytest

from siftr.atomic import atomic_write_text


def test_writes_the_text(tmp_path: Path):
    target = tmp_path / "journal.jsonl"

    atomic_write_text(target, "hello\n")

    assert target.read_text() == "hello\n"


def test_creates_missing_parent_directories(tmp_path: Path):
    target = tmp_path / "deep" / "nested" / "config.yaml"

    atomic_write_text(target, "watch_dirs: []\n")

    assert target.read_text() == "watch_dirs: []\n"


def test_leaves_no_scratch_file_behind(tmp_path: Path):
    atomic_write_text(tmp_path / "journal.jsonl", "x")

    assert [p.name for p in tmp_path.iterdir()] == ["journal.jsonl"]


def test_a_failure_mid_write_leaves_the_original_untouched(tmp_path: Path, monkeypatch):
    target = tmp_path / "journal.jsonl"
    atomic_write_text(target, "the good original\n")

    def _boom(*args, **kwargs):
        raise RuntimeError("crash between write and rename")

    monkeypatch.setattr(os, "replace", _boom)

    with pytest.raises(RuntimeError):
        atomic_write_text(target, "a replacement that never lands")

    assert target.read_text() == "the good original\n"
    assert [p.name for p in tmp_path.iterdir()] == ["journal.jsonl"]  # scratch cleaned up


def test_concurrent_writers_do_not_fight_over_one_scratch_file(tmp_path: Path):
    # The regression this exists for: a fixed "<name>.tmp" meant every
    # writer shared one scratch file, so each one's rename pulled the
    # ground out from under the others - measured around 50% spurious
    # FileNotFoundError with only two writers, plus a real window for one
    # writer to publish another's half-written bytes. `siftr web` and
    # `siftr run` are ordinary to have open at once, and both compact the
    # same caches.
    target = tmp_path / "cache.jsonl"
    errors: list[Exception] = []
    barrier = threading.Barrier(4)

    def _write(char: str) -> None:
        barrier.wait()
        for _ in range(40):
            try:
                atomic_write_text(target, char * 2000)
            except Exception as e:  # noqa: BLE001 - the point is to catch anything
                errors.append(e)

    threads = [threading.Thread(target=_write, args=(c,)) for c in "ABCD"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    body = target.read_text()
    assert len(set(body)) == 1 and len(body) == 2000  # one writer's content, not a blend
    assert [p.name for p in tmp_path.iterdir()] == ["cache.jsonl"]


def test_an_existing_files_permissions_are_preserved(tmp_path: Path):
    # Rewriting a file must never quietly change who can read it.
    target = tmp_path / "config.yaml"
    atomic_write_text(target, "first\n")
    target.chmod(0o644)

    atomic_write_text(target, "second\n")

    assert target.stat().st_mode & 0o777 == 0o644


def test_a_newly_created_file_is_private(tmp_path: Path):
    # Journals, caches and configs here are full of personal file paths.
    target = tmp_path / "journal.jsonl"

    atomic_write_text(target, "x")

    assert target.stat().st_mode & 0o777 == 0o600
