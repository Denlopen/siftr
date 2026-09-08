import json
from pathlib import Path

from siftr.storage.jsonl import KeyedJsonlStore, JsonlStore


# --- JsonlStore --------------------------------------------------------------


def test_append_then_read_round_trips(tmp_path: Path):
    store = JsonlStore(tmp_path / "s.jsonl")

    store.append({"a": 1})
    store.append({"a": 2})

    assert store.read_all() == [{"a": 1}, {"a": 2}]


def test_append_creates_missing_parent_directories(tmp_path: Path):
    store = JsonlStore(tmp_path / "deep" / "nested" / "s.jsonl")

    store.append({"a": 1})

    assert store.path.exists()


def test_reading_a_file_that_was_never_written_is_empty(tmp_path: Path):
    assert JsonlStore(tmp_path / "s.jsonl").read_all() == []


def test_blank_lines_are_ignored(tmp_path: Path):
    path = tmp_path / "s.jsonl"
    path.write_text('{"a": 1}\n\n\n{"a": 2}\n')

    assert JsonlStore(path).read_all() == [{"a": 1}, {"a": 2}]


def test_a_truncated_final_line_does_not_make_the_file_unreadable(tmp_path: Path):
    # A crash partway through append() leaves exactly this. Raising on it
    # used to take down every reader of the file - permanently, over one
    # bad line among otherwise perfectly good ones.
    path = tmp_path / "s.jsonl"
    store = JsonlStore(path)
    store.append({"a": 1})
    with path.open("a", encoding="utf-8") as f:
        f.write('{"a": ')

    assert store.read_all() == [{"a": 1}]


def test_a_damaged_line_is_left_on_disk(tmp_path: Path):
    # Never repair in place: rewriting a file to drop bytes we couldn't
    # parse is how a recoverable problem becomes an unrecoverable one.
    path = tmp_path / "s.jsonl"
    store = JsonlStore(path)
    store.append({"a": 1})
    with path.open("a", encoding="utf-8") as f:
        f.write("not json at all\n")

    store.read_all()

    assert "not json at all" in path.read_text()


def test_decode_all_skips_rows_the_decoder_rejects(tmp_path: Path):
    # Valid JSON, but not carrying what the real type needs - an older
    # format, a hand-edited file, a line truncated on a field boundary.
    path = tmp_path / "s.jsonl"
    path.write_text('{"a": 1}\n{"wrong": "shape"}\n{"a": 3}\n')

    assert JsonlStore(path).decode_all(lambda row: row["a"]) == [1, 3]


def test_rewrite_replaces_the_file_and_leaves_no_scratch(tmp_path: Path):
    store = JsonlStore(tmp_path / "s.jsonl")
    store.append({"a": 1})

    store.rewrite([{"b": 2}])

    assert store.read_all() == [{"b": 2}]
    assert [p.name for p in tmp_path.iterdir()] == ["s.jsonl"]


def test_line_count_tracks_what_is_on_disk(tmp_path: Path):
    store = JsonlStore(tmp_path / "s.jsonl")
    assert store.read_all() == [] and store.line_count == 0

    store.append({"a": 1})
    store.append({"a": 2})
    assert store.line_count == 2

    store.rewrite([{"a": 1}])
    assert store.line_count == 1


# --- KeyedJsonlStore ---------------------------------------------------------


def test_last_write_for_a_key_wins(tmp_path: Path):
    path = tmp_path / "s.jsonl"
    store = KeyedJsonlStore(path)
    store.put("k", {"key": "k", "v": 1})
    store.put("k", {"key": "k", "v": 2})

    assert store.get("k") == {"key": "k", "v": 2}
    assert KeyedJsonlStore(path).get("k") == {"key": "k", "v": 2}  # and across a reload


def test_missing_key_is_none(tmp_path: Path):
    assert KeyedJsonlStore(tmp_path / "s.jsonl").get("nope") is None


def test_rows_without_a_usable_key_are_skipped(tmp_path: Path):
    path = tmp_path / "s.jsonl"
    path.write_text('{"key": "good", "v": 1}\n{"no_key": true}\n{"key": 42}\n')

    store = KeyedJsonlStore(path)

    assert store.get("good") == {"key": "good", "v": 1}


def test_a_store_full_of_superseded_rows_is_compacted_on_load(tmp_path: Path):
    path = tmp_path / "s.jsonl"
    store = KeyedJsonlStore(path)
    for i in range(1200):
        store.put("same", {"key": "same", "v": i})
    assert sum(1 for _ in path.open()) == 1200

    reloaded = KeyedJsonlStore(path)

    assert sum(1 for _ in path.open()) == 1
    assert reloaded.get("same") == {"key": "same", "v": 1199}


def test_a_small_store_is_left_alone(tmp_path: Path):
    path = tmp_path / "s.jsonl"
    store = KeyedJsonlStore(path)
    for i in range(20):
        store.put("same", {"key": "same", "v": i})

    KeyedJsonlStore(path)

    assert sum(1 for _ in path.open()) == 20


def test_a_store_of_mostly_distinct_keys_is_left_alone(tmp_path: Path):
    path = tmp_path / "s.jsonl"
    store = KeyedJsonlStore(path)
    for i in range(1200):
        store.put(f"k{i}", {"key": f"k{i}"})

    KeyedJsonlStore(path)

    assert sum(1 for _ in path.open()) == 1200


def test_concurrent_puts_never_interleave_partial_lines(tmp_path: Path):
    # planner.py classifies concurrently, so two threads really do append
    # at the same instant - without the lock they corrupt the file rather
    # than merely racing over which value wins.
    import threading

    path = tmp_path / "s.jsonl"
    store = KeyedJsonlStore(path)
    barrier = threading.Barrier(4)

    def _write(n: int) -> None:
        barrier.wait()
        for i in range(50):
            store.put(f"k{n}-{i}", {"key": f"k{n}-{i}", "v": "x" * 200})

    threads = [threading.Thread(target=_write, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with path.open() as f:
        for line in f:
            json.loads(line)  # every line is intact JSON
    assert sum(1 for _ in path.open()) == 200
