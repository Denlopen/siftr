import os
import shutil
from datetime import datetime
from pathlib import Path

import pymupdf

from siftr.core import extractor
from siftr.core.scanner import build_record
from siftr.models import FileRecord
from siftr.storage.extraction_cache import ExtractionCache, cached_enrich, make_key

MTIME = datetime(2026, 8, 21, 12, 0, 0)


def _record(name: str, **overrides) -> FileRecord:
    defaults = dict(
        path=Path("/watched") / name,
        size_bytes=1000,
        modified_at=MTIME,
        extension=Path(name).suffix.lower(),
        content_sample="sample-of-the-real-bytes",
    )
    return FileRecord(**{**defaults, **overrides})


def _scanned_pdf_bytes() -> bytes:
    """A real, valid PDF whose only page is a raster image of text - has no
    text layer, so extractor.py has to render it (see test_extractor.py for
    the same technique)."""
    src = pymupdf.open()
    page = src.new_page(width=200, height=100)
    page.insert_text((10, 40), "RECEIPT", fontsize=14)
    image_bytes = page.get_pixmap(dpi=100).tobytes(output="jpg", jpg_quality=70)

    scanned = pymupdf.open()
    scanned_page = scanned.new_page(width=200, height=100)
    scanned_page.insert_image(scanned_page.rect, stream=image_bytes)
    return scanned.tobytes()


# --- ExtractionCache ---------------------------------------------------------


def test_put_then_get_round_trips_text_fields(tmp_path: Path):
    cache = ExtractionCache(tmp_path / "cache.jsonl")

    cache.put("key1", content_snippet="hello world", exif={"camera_make": "Canon"}, page_image=None)

    assert cache.get("key1") == {"content_snippet": "hello world", "exif": {"camera_make": "Canon"}, "page_image": None}


def test_page_image_bytes_round_trip_exactly(tmp_path: Path):
    cache = ExtractionCache(tmp_path / "cache.jsonl")
    original_bytes = _scanned_pdf_bytes()  # arbitrary real binary data, not just JPEG

    cache.put("key1", content_snippet=None, exif=None, page_image=original_bytes)

    assert cache.get("key1")["page_image"] == original_bytes


def test_missing_key_returns_none(tmp_path: Path):
    cache = ExtractionCache(tmp_path / "cache.jsonl")

    assert cache.get("no-such-key") is None


def test_cache_persists_across_instances(tmp_path: Path):
    path = tmp_path / "cache.jsonl"
    ExtractionCache(path).put("key1", content_snippet="hello", exif=None, page_image=None)

    reloaded = ExtractionCache(path)

    assert reloaded.get("key1")["content_snippet"] == "hello"


def test_later_write_for_the_same_key_wins_on_reload(tmp_path: Path):
    path = tmp_path / "cache.jsonl"
    cache = ExtractionCache(path)
    cache.put("key1", content_snippet="first", exif=None, page_image=None)
    cache.put("key1", content_snippet="second", exif=None, page_image=None)

    reloaded = ExtractionCache(path)

    assert reloaded.get("key1")["content_snippet"] == "second"


def test_append_creates_missing_parent_directories(tmp_path: Path):
    cache = ExtractionCache(tmp_path / "nested" / "dirs" / "cache.jsonl")

    cache.put("key1", content_snippet=None, exif=None, page_image=None)

    assert cache.path.exists()


# --- make_key ----------------------------------------------------------------


def test_same_inputs_produce_the_same_key():
    assert make_key(_record("notes.py")) == make_key(_record("notes.py"))


def test_key_ignores_absolute_path():
    # The point: a file classified from a backup copy and its live original
    # (byte-identical, different location) share a hit.
    a = _record("notes.py")
    b = _record("notes.py", path=Path("/some/other/location") / "notes.py")

    assert make_key(a) == make_key(b)


def test_different_content_changes_the_key_despite_identical_metadata(tmp_path: Path):
    # The regression this exists for: name + extension + size + mtime was
    # treated as a file's identity, but two genuinely different files match
    # on all four routinely (`cp -p`, `tar -x`, `rsync -t`, or just two
    # project folders under one watch dir). Because this cache feeds the
    # classifier, a collision meant file B being classified from file A's
    # extracted text and filed on a reason about a different file.
    a = _record("report.pdf", content_sample="hash-of-the-invoice")
    b = _record("report.pdf", content_sample="hash-of-the-contract")

    assert make_key(a) != make_key(b)


def test_real_files_with_identical_metadata_but_different_bytes_do_not_collide(tmp_path: Path):
    # The same thing again, end to end through the real scanner rather than
    # a hand-built record - this is the exact shape a `cp -p` produces.
    first_dir, second_dir = tmp_path / "one", tmp_path / "two"
    first_dir.mkdir()
    second_dir.mkdir()
    a = first_dir / "report.pdf"
    b = second_dir / "report.pdf"
    invoice = "INVOICE Acme 4471 total due 1,240.00"
    contract = "CONTRACT signed by Bob on the 3rd".ljust(len(invoice))  # same size, same name
    a.write_text(invoice)
    b.write_text(contract)
    assert a.stat().st_size == b.stat().st_size
    os.utime(b, (a.stat().st_atime, a.stat().st_mtime))  # same mtime, as cp -p leaves it

    assert make_key(build_record(a)) != make_key(build_record(b))


def test_a_byte_identical_copy_elsewhere_still_shares_a_key(tmp_path: Path):
    # The property that makes this key ignore location in the first place,
    # and the reason the fix samples content rather than adding the path.
    original_dir, backup_dir = tmp_path / "live", tmp_path / "backup"
    original_dir.mkdir()
    backup_dir.mkdir()
    original = original_dir / "report.pdf"
    backup = backup_dir / "report.pdf"
    original.write_text("INVOICE Acme 4471")
    shutil.copy2(original, backup)  # preserves mtime, same as a real backup tool

    assert make_key(build_record(original)) == make_key(build_record(backup))


def test_a_large_files_tail_is_sampled_not_just_its_head(tmp_path: Path):
    # Two files sharing a long identical prefix - two exports from the same
    # tool, two archives with the same header - must still be told apart.
    head = b"X" * (200 * 1024)
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(head + b"ending one")
    b.write_bytes(head + b"ending two")
    os.utime(b, (a.stat().st_atime, a.stat().st_mtime))

    assert make_key(build_record(a)) != make_key(build_record(b))


def test_an_unreadable_file_still_produces_a_key(tmp_path: Path):
    # Degrades to the old metadata-only behavior rather than raising.
    missing = tmp_path / "vanished.pdf"
    record = _record("vanished.pdf", path=missing, content_sample=None)

    assert make_key(record)


def test_different_filename_changes_the_key():
    assert make_key(_record("a.py")) != make_key(_record("b.py"))


def test_different_size_changes_the_key():
    assert make_key(_record("notes.py", size_bytes=1)) != make_key(_record("notes.py", size_bytes=2))


def test_different_mtime_changes_the_key():
    a = _record("notes.py")
    b = _record("notes.py", modified_at=datetime(2026, 1, 1))

    assert make_key(a) != make_key(b)


# --- cached_enrich -----------------------------------------------------------


def test_cache_miss_calls_the_real_extractor_and_stores_the_result(tmp_path: Path):
    py_path = tmp_path / "script.py"
    py_path.write_text("print('hello')")
    record = FileRecord(path=py_path, size_bytes=py_path.stat().st_size, modified_at=MTIME, extension=".py")
    cache = ExtractionCache(tmp_path / "cache.jsonl")

    enriched = cached_enrich(record, cache)

    assert enriched.content_snippet == "print('hello')"
    assert cache.get(make_key(record))["content_snippet"] == "print('hello')"


def test_cache_hit_skips_the_real_extractor(tmp_path: Path, monkeypatch):
    py_path = tmp_path / "script.py"
    py_path.write_text("print('hello')")
    record = FileRecord(path=py_path, size_bytes=py_path.stat().st_size, modified_at=MTIME, extension=".py")
    cache = ExtractionCache(tmp_path / "cache.jsonl")
    cache.put(make_key(record), content_snippet="cached content", exif=None, page_image=None)

    def _boom(record):
        raise AssertionError("the real extractor should never be called on a cache hit")

    monkeypatch.setattr(extractor, "enrich", _boom)

    enriched = cached_enrich(record, cache)

    assert enriched.content_snippet == "cached content"


def test_a_scanned_pdfs_page_image_is_cached_and_reused(tmp_path: Path, monkeypatch):
    pdf_path = tmp_path / "receipt.pdf"
    pdf_path.write_bytes(_scanned_pdf_bytes())
    record = FileRecord(path=pdf_path, size_bytes=pdf_path.stat().st_size, modified_at=MTIME, extension=".pdf")
    cache = ExtractionCache(tmp_path / "cache.jsonl")

    first = cached_enrich(record, cache)
    assert first.content_snippet is None  # confirms it's genuinely a scan
    assert first.page_image is not None

    def _boom(record):
        raise AssertionError("the real extractor should never be called on a cache hit")

    monkeypatch.setattr(extractor, "enrich", _boom)

    second = cached_enrich(record, cache)

    assert second.page_image == first.page_image


# --- compaction --------------------------------------------------------------


def test_a_cache_full_of_superseded_lines_is_compacted_on_load(tmp_path: Path):
    # Append-only with last-write-wins meant a key rewritten N times left
    # N-1 dead lines behind it forever - the file only ever grew. Worst for
    # the extraction cache, whose entries carry base64 page images and are
    # re-appended in full whenever a file's mtime changes.
    path = tmp_path / "cache.jsonl"
    cache = ExtractionCache(path)
    for i in range(1200):
        cache.put("same-key", "snippet", None, None)
    assert sum(1 for _ in path.open()) == 1200

    reloaded = ExtractionCache(path)

    assert sum(1 for _ in path.open()) == 1
    assert reloaded.get("same-key") is not None
    assert [p.name for p in tmp_path.iterdir()] == ["cache.jsonl"]


def test_compaction_keeps_the_most_recent_value_for_each_key(tmp_path: Path):
    path = tmp_path / "cache.jsonl"
    cache = ExtractionCache(path)
    for i in range(1200):
        cache.put("same-key", f"snippet {i}", None, None)

    reloaded = ExtractionCache(path)

    assert reloaded.get("same-key")["content_snippet"] == "snippet 1199"


def test_a_small_cache_is_left_alone(tmp_path: Path):
    # Below the floor there's nothing worth rewriting a file for.
    path = tmp_path / "cache.jsonl"
    cache = ExtractionCache(path)
    for i in range(20):
        cache.put("same-key", "snippet", None, None)

    ExtractionCache(path)

    assert sum(1 for _ in path.open()) == 20


def test_a_cache_of_mostly_distinct_keys_is_left_alone(tmp_path: Path):
    # Plenty of lines, but almost nothing superseded - compacting would
    # rewrite the whole file to remove nothing.
    path = tmp_path / "cache.jsonl"
    cache = ExtractionCache(path)
    for i in range(1200):
        cache.put(f"key-{i}", "snippet", None, None)

    ExtractionCache(path)

    assert sum(1 for _ in path.open()) == 1200
