import threading
from datetime import datetime
from pathlib import Path

from siftr.config import Config
from siftr.core.classifier import Resolver, Route, Strategy, Suggestion, route_for
from siftr.models import FileRecord
from siftr.storage.cache import CachingResolver, ClassificationCache, make_key

TAXONOMY = {"Images/Photos": "photos, camera images"}
MTIME = datetime(2026, 8, 21, 12, 0, 0)


def _record(name: str = "photo.jpg", **overrides) -> FileRecord:
    defaults = dict(
        path=Path("/watched") / name,
        size_bytes=1000,
        modified_at=MTIME,
        extension=Path(name).suffix.lower(),
    )
    return FileRecord(**{**defaults, **overrides})


def _suggestion(**overrides) -> Suggestion:
    defaults = dict(category="Images/Photos", destination_subpath="Images/Photos/photo.jpg", confidence=0.9, reason="test")
    return Suggestion(**{**defaults, **overrides})


# --- ClassificationCache ---------------------------------------------------


def test_put_then_get_round_trips(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    suggestion = _suggestion()

    cache.put("key1", suggestion)

    assert cache.get("key1") == suggestion


def test_missing_key_returns_none(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "cache.jsonl")

    assert cache.get("no-such-key") is None


def test_cache_persists_across_instances(tmp_path: Path):
    path = tmp_path / "cache.jsonl"
    ClassificationCache(path).put("key1", _suggestion())

    reloaded = ClassificationCache(path)

    assert reloaded.get("key1") == _suggestion()


def test_later_write_for_the_same_key_wins_on_reload(tmp_path: Path):
    path = tmp_path / "cache.jsonl"
    cache = ClassificationCache(path)
    cache.put("key1", _suggestion(category="Images/Photos"))
    cache.put("key1", _suggestion(category="Images/Screenshots"))

    reloaded = ClassificationCache(path)

    assert reloaded.get("key1").category == "Images/Screenshots"


def test_append_creates_missing_parent_directories(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "nested" / "dirs" / "cache.jsonl")

    cache.put("key1", _suggestion())

    assert cache.path.exists()


def _config(**overrides) -> Config:
    defaults = dict(
        watch_dirs=[Path("/watched")], ignore_patterns=[], taxonomy=dict(TAXONOMY), custom_rules=[],
        confidence_threshold=0.6, classifier_backend="ollama", classifier_model="llama3.2",
        classifier_timeout_seconds=30.0, classifier_vision_model=None, classifier_max_concurrency=4,
        classifier_suggest_filenames_text=False, classifier_suggest_filenames_vision=False,
        classifier_flag_handwriting=False,
    )
    return Config(**{**defaults, **overrides})


def _route(record, **config_overrides) -> Route:
    return route_for(record, _config(**config_overrides))


def _key(record, taxonomy=None, model="llama3.2", vision_model=None, **config_overrides) -> str:
    """The key exactly as production builds it: from the Route the
    dispatcher will actually execute, never from a guess about it."""
    taxonomy = TAXONOMY if taxonomy is None else taxonomy
    config = _config(
        taxonomy=dict(taxonomy), classifier_model=model, classifier_vision_model=vision_model,
        **config_overrides,
    )
    return make_key(record, taxonomy, route_for(record, config), model, vision_model)



# --- make_key ----------------------------------------------------------------


def test_same_inputs_produce_the_same_key():
    a = _key(_record())
    b = _key(_record())

    assert a == b


def test_key_ignores_absolute_path(tmp_path: Path):
    # The whole point: the same file classified from two different
    # locations (e.g. a backup copy vs the live original) must share a hit.
    record_a = _record()
    record_b = _record(path=Path("/some/other/location") / "photo.jpg")

    assert _key(record_a) == _key(record_b)


def test_different_filename_changes_the_key():
    a = _key(_record("photo.jpg"))
    b = _key(_record("other.jpg"))

    assert a != b


def test_different_content_snippet_changes_the_key():
    a = _key(_record(content_snippet="hello"))
    b = _key(_record(content_snippet="goodbye"))

    assert a != b


def test_different_taxonomy_changes_the_key():
    a = _key(_record())
    b = _key(_record(), taxonomy={"Documents/Invoices": "receipts"})

    assert a != b


def test_different_model_changes_the_key():
    a = _key(_record())
    b = _key(_record(), model="qwen2.5")

    assert a != b


def test_different_prompt_version_changes_the_key(monkeypatch):
    # without this, editing a prompt template's wording would silently keep
    # serving cached answers generated under the old wording forever - none
    # of the other key inputs change just because the prompt text did
    import siftr.storage.cache as cache_module

    monkeypatch.setattr(cache_module, "PROMPT_VERSION", "version-a")
    a = _key(_record())
    monkeypatch.setattr(cache_module, "PROMPT_VERSION", "version-b")
    b = _key(_record())

    assert a != b


def test_different_vision_model_changes_the_key():
    a = _key(_record())
    b = _key(_record(), vision_model="llava:7b")

    assert a != b


def test_suggest_filenames_text_changes_the_key_for_an_eligible_file():
    # _record() defaults to "photo.jpg" with no vision_model, so it takes
    # the text path - eligible for a suggested rename via the text flag
    a = _key(_record(), classifier_suggest_filenames_text=False)
    b = _key(_record(), classifier_suggest_filenames_text=True)

    assert a != b


def test_suggest_filenames_vision_changes_the_key_when_the_record_takes_the_vision_path():
    # a "vision_model" is set and the record has no content_snippet, so
    # wants_vision_classification() routes it through vision - the vision
    # flag is the one that should matter here, not the text flag
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    a = _key(record, vision_model="llava:7b", classifier_suggest_filenames_vision=False)
    b = _key(record, vision_model="llava:7b", classifier_suggest_filenames_vision=True)

    assert a != b


def test_suggest_filenames_text_does_not_affect_a_record_that_takes_the_vision_path():
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    a = _key(record, vision_model="llava:7b", classifier_suggest_filenames_text=False)
    b = _key(record, vision_model="llava:7b", classifier_suggest_filenames_text=True)

    assert a == b


def test_flag_handwriting_changes_the_key_when_the_record_takes_the_vision_path():
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    a = _key(record, vision_model="llava:7b", classifier_flag_handwriting=False)
    b = _key(record, vision_model="llava:7b", classifier_flag_handwriting=True)

    assert a != b


def test_flag_handwriting_does_not_change_the_key_for_a_text_classified_record():
    # no vision_model configured - "photo.jpg" takes the text path, where
    # handwriting detection can never fire, so the flag must be irrelevant
    a = _key(_record(), classifier_flag_handwriting=False)
    b = _key(_record(), classifier_flag_handwriting=True)

    assert a == b


def test_suggest_filenames_does_not_change_the_key_for_source_code():
    # a code file is never asked regardless of either flag, so toggling
    # them must not invalidate cache entries the flags never actually affect
    a = _key(_record("script.py"), classifier_suggest_filenames_text=False)
    b = _key(_record("script.py"), classifier_suggest_filenames_text=True)

    assert a == b


def test_suggestion_with_a_suggested_filename_round_trips_through_the_cache(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    suggestion = _suggestion(suggested_filename="Acme Invoice 4471")

    cache.put("key1", suggestion)

    assert cache.get("key1").suggested_filename == "Acme Invoice 4471"


# --- CachingResolver -------------------------------------------------------


class _CountingResolver(Resolver):
    def __init__(self, suggestion: Suggestion):
        self.suggestion = suggestion
        self.calls = 0

    def resolve(self, record, taxonomy, route):
        self.calls += 1
        return self.suggestion

    def check_ready(self):
        self.ready_checked = True


def test_cache_miss_calls_inner_and_stores_result(tmp_path: Path):
    inner = _CountingResolver(_suggestion(confidence=0.9))
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    classifier = CachingResolver(inner, cache, "llama3.2")

    suggestion = classifier.resolve(_record(), TAXONOMY, _route(_record()))

    assert suggestion == _suggestion(confidence=0.9)
    assert inner.calls == 1
    assert cache.get(_key(_record())) == _suggestion(confidence=0.9)


def test_cache_hit_skips_the_inner_classifier(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    cache.put(_key(_record()), _suggestion(reason="cached answer"))
    inner = _CountingResolver(_suggestion(reason="should not be called"))
    classifier = CachingResolver(inner, cache, "llama3.2")

    suggestion = classifier.resolve(_record(), TAXONOMY, _route(_record()))

    assert suggestion.reason == "cached answer"
    assert inner.calls == 0


def test_zero_confidence_result_is_never_cached(tmp_path: Path):
    inner = _CountingResolver(_suggestion(category="Unsorted", confidence=0.0, reason="ollama classification failed"))
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    classifier = CachingResolver(inner, cache, "llama3.2")

    classifier.resolve(_record(), TAXONOMY, _route(_record()))
    classifier.resolve(_record(), TAXONOMY, _route(_record()))

    assert inner.calls == 2  # never cached, so the second call hit the inner classifier again


def test_check_ready_delegates_to_the_inner_classifier(tmp_path: Path):
    inner = _CountingResolver(_suggestion())
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    classifier = CachingResolver(inner, cache, "llama3.2")

    classifier.check_ready()

    assert inner.ready_checked is True


def test_a_different_route_is_a_different_cache_entry(tmp_path: Path):
    # The route is part of the key, so the same file asked a different
    # question gets its own entry rather than being served an answer to the
    # question that wasn't asked.
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    inner = _CountingResolver(_suggestion())
    caching = CachingResolver(inner, cache, "llama3.2")

    caching.resolve(_record(), TAXONOMY, _route(_record()))  # "photo.jpg" - rename-eligible
    caching.resolve(_record(), TAXONOMY, _route(_record(), classifier_suggest_filenames_text=True))

    assert inner.calls == 2  # different routes, so both were genuine misses


def test_the_vision_flag_separates_entries_on_the_vision_path(tmp_path: Path):
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    inner = _CountingResolver(_suggestion())
    caching = CachingResolver(inner, cache, "llama3.2", "llava:7b")

    caching.resolve(record, TAXONOMY, _route(record, classifier_vision_model="llava:7b"))
    caching.resolve(
        record,
        TAXONOMY,
        _route(record, classifier_vision_model="llava:7b", classifier_suggest_filenames_vision=True),
    )

    assert inner.calls == 2


def test_handwriting_separates_entries_on_the_vision_path(tmp_path: Path):
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    inner = _CountingResolver(_suggestion())
    caching = CachingResolver(inner, cache, "llama3.2", "llava:7b")

    caching.resolve(record, TAXONOMY, _route(record, classifier_vision_model="llava:7b"))
    caching.resolve(
        record,
        TAXONOMY,
        _route(record, classifier_vision_model="llava:7b", classifier_flag_handwriting=True),
    )

    assert inner.calls == 2


def test_the_key_follows_the_route_that_will_actually_run(tmp_path: Path):
    # The regression this whole refactor closes. make_key used to re-derive
    # the path it thought classify() would take, and could be wrong: an
    # unreadable image made classify() fall back to text while the key
    # still said vision, so a text-derived answer was stored under a vision
    # key and served back on a later run. The route is now decided once and
    # handed to both, so the key cannot describe a different question than
    # the one that gets asked.
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    text_route = _route(record)
    vision_route = _route(record, classifier_vision_model="llava:7b")

    assert Strategy.VISION_LLM in vision_route.strategies
    assert Strategy.VISION_LLM not in text_route.strategies
    assert make_key(record, TAXONOMY, text_route, "llama3.2", None) != make_key(
        record, TAXONOMY, vision_route, "llama3.2", "llava:7b"
    )


# --- thread-safety: planner.py now classifies concurrently -----------------


def test_concurrent_puts_do_not_corrupt_the_cache_file(tmp_path: Path):
    path = tmp_path / "cache.jsonl"
    cache = ClassificationCache(path)
    n = 50
    # A barrier forces every thread to reach cache.put() at nearly the same
    # instant, maximizing the chance of exposing a race - without the lock
    # in ClassificationCache, this reliably corrupts the file (interleaved
    # partial JSON lines) or drops entries.
    barrier = threading.Barrier(n)

    def _write(i: int) -> None:
        barrier.wait()
        cache.put(f"key{i}", _suggestion(reason=f"reason{i}"))

    threads = [threading.Thread(target=_write, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Reloading from disk (not the in-memory instance) proves the file
    # itself is intact - a corrupted line would raise json.JSONDecodeError
    # here before any assertion even runs.
    reloaded = ClassificationCache(path)
    for i in range(n):
        entry = reloaded.get(f"key{i}")
        assert entry is not None
        assert entry.reason == f"reason{i}"


# --- compaction --------------------------------------------------------------


def test_a_cache_full_of_superseded_lines_is_compacted_on_load(tmp_path: Path):
    # Append-only with last-write-wins meant a key rewritten N times left
    # N-1 dead lines behind it forever - the file only ever grew. Worst for
    # the extraction cache, whose entries carry base64 page images and are
    # re-appended in full whenever a file's mtime changes.
    path = tmp_path / "cache.jsonl"
    cache = ClassificationCache(path)
    for i in range(1200):
        cache.put("same-key", _suggestion())
    assert sum(1 for _ in path.open()) == 1200

    reloaded = ClassificationCache(path)

    assert sum(1 for _ in path.open()) == 1
    assert reloaded.get("same-key") is not None
    assert [p.name for p in tmp_path.iterdir()] == ["cache.jsonl"]


def test_compaction_keeps_the_most_recent_value_for_each_key(tmp_path: Path):
    path = tmp_path / "cache.jsonl"
    cache = ClassificationCache(path)
    for i in range(1200):
        cache.put("same-key", _suggestion(reason=f"reason {i}"))

    reloaded = ClassificationCache(path)

    assert reloaded.get("same-key").reason == "reason 1199"


def test_a_small_cache_is_left_alone(tmp_path: Path):
    # Below the floor there's nothing worth rewriting a file for.
    path = tmp_path / "cache.jsonl"
    cache = ClassificationCache(path)
    for i in range(20):
        cache.put("same-key", _suggestion())

    ClassificationCache(path)

    assert sum(1 for _ in path.open()) == 20


def test_a_cache_of_mostly_distinct_keys_is_left_alone(tmp_path: Path):
    # Plenty of lines, but almost nothing superseded - compacting would
    # rewrite the whole file to remove nothing.
    path = tmp_path / "cache.jsonl"
    cache = ClassificationCache(path)
    for i in range(1200):
        cache.put(f"key-{i}", _suggestion())

    ClassificationCache(path)

    assert sum(1 for _ in path.open()) == 1200
