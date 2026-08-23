import os
from pathlib import Path

import pytest

from siftr.core.scanner import UnsafeScanRoot, WatchDirNotFound, scan


def _touch(path: Path, content: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def test_finds_files_and_reads_basic_fields(tmp_path: Path):
    _touch(tmp_path / "report.pdf")
    _touch(tmp_path / "photo.JPG")

    records = scan(tmp_path, ignore_patterns=[])

    by_name = {r.path.name: r for r in records}
    assert set(by_name) == {"report.pdf", "photo.JPG"}
    assert by_name["report.pdf"].extension == ".pdf"
    assert by_name["photo.JPG"].size_bytes == 1
    assert by_name["photo.JPG"].mime_type == "image/jpeg"


def test_dotfiles_and_dotdirs_are_ignored(tmp_path: Path):
    _touch(tmp_path / ".hidden")
    _touch(tmp_path / ".git" / "config")
    _touch(tmp_path / "visible.txt")

    records = scan(tmp_path, ignore_patterns=[".*"])

    assert [r.path.name for r in records] == ["visible.txt"]


def test_directory_glob_pattern_prunes_nested_dirs(tmp_path: Path):
    _touch(tmp_path / "node_modules" / "some_pkg" / "index.js")
    _touch(tmp_path / "src" / "app.py")

    records = scan(tmp_path, ignore_patterns=["node_modules/**"])

    assert [r.path.name for r in records] == ["app.py"]


def test_bare_directory_name_pattern_matches_at_any_depth(tmp_path: Path):
    _touch(tmp_path / "node_modules" / "index.js")
    _touch(tmp_path / "src" / "node_modules" / "nested.js")
    _touch(tmp_path / "src" / "app.py")

    records = scan(tmp_path, ignore_patterns=["node_modules/**"])

    assert [r.path.name for r in records] == ["app.py"]


def test_slash_qualified_pattern_is_anchored_to_the_watch_dir_not_matched_by_basename(tmp_path: Path):
    # "build/tmp/**" names a specific path from the watch dir root - a
    # same-named "tmp" directory living somewhere else must not be pruned.
    _touch(tmp_path / "build" / "tmp" / "cache.o")
    _touch(tmp_path / "build" / "output.bin")
    _touch(tmp_path / "other" / "tmp" / "keep.txt")

    records = scan(tmp_path, ignore_patterns=["build/tmp/**"])

    assert {r.path.name for r in records} == {"output.bin", "keep.txt"}


def test_slash_qualified_file_pattern_matches_the_exact_relative_path(tmp_path: Path):
    _touch(tmp_path / "config" / "local.yaml")
    _touch(tmp_path / "other" / "config" / "local.yaml")

    records = scan(tmp_path, ignore_patterns=["config/local.yaml"])

    assert [r.path.name for r in records] == ["local.yaml"]
    assert records[0].path == tmp_path / "other" / "config" / "local.yaml"


def test_wildcard_file_pattern_is_ignored(tmp_path: Path):
    _touch(tmp_path / "cache.tmp")
    _touch(tmp_path / "keep.txt")

    records = scan(tmp_path, ignore_patterns=["*.tmp"])

    assert [r.path.name for r in records] == ["keep.txt"]


@pytest.mark.parametrize("system_dir", ["/", "/etc", "/etc/ssh", "/usr/bin"])
def test_refuses_to_scan_protected_system_directories(system_dir):
    with pytest.raises(UnsafeScanRoot):
        scan(Path(system_dir), ignore_patterns=[])


def test_a_nonexistent_watch_dir_raises_instead_of_silently_returning_nothing(tmp_path: Path):
    # without this, a typo'd or deleted/moved watch_dir in config.yaml is
    # indistinguishable from a real, existing folder that's genuinely empty
    with pytest.raises(WatchDirNotFound):
        scan(tmp_path / "does_not_exist", ignore_patterns=[])


def test_a_watch_dir_that_is_actually_a_file_raises(tmp_path: Path):
    a_file = tmp_path / "not_a_directory.txt"
    a_file.write_text("oops")

    with pytest.raises(WatchDirNotFound):
        scan(a_file, ignore_patterns=[])


def test_does_not_follow_symlinks_out_of_the_watch_dir(tmp_path: Path):
    watch_dir = tmp_path / "watched"
    outside_dir = tmp_path / "outside"
    _touch(outside_dir / "secret.txt")
    watch_dir.mkdir()
    os.symlink(outside_dir, watch_dir / "escape_hatch", target_is_directory=True)

    records = scan(watch_dir, ignore_patterns=[])

    assert records == []
