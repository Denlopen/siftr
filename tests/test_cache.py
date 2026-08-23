import threading
from datetime import datetime
from pathlib import Path

from siftr.core.classifier import Classifier, Suggestion
from siftr.models import FileRecord
from siftr.storage.cache import CachingClassifier, ClassificationCache, make_key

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


# --- make_key ----------------------------------------------------------------


def test_same_inputs_produce_the_same_key():
    a = make_key(_record(), TAXONOMY, "llama3.2", None)
    b = make_key(_record(), TAXONOMY, "llama3.2", None)

    assert a == b


def test_key_ignores_absolute_path(tmp_path: Path):
    # The whole point: the same file classified from two different
    # locations (e.g. a backup copy vs the live original) must share a hit.
    record_a = _record()
    record_b = _record(path=Path("/some/other/location") / "photo.jpg")

    assert make_key(record_a, TAXONOMY, "llama3.2", None) == make_key(record_b, TAXONOMY, "llama3.2", None)


def test_different_filename_changes_the_key():
    a = make_key(_record("photo.jpg"), TAXONOMY, "llama3.2", None)
    b = make_key(_record("other.jpg"), TAXONOMY, "llama3.2", None)

    assert a != b


def test_different_content_snippet_changes_the_key():
    a = make_key(_record(content_snippet="hello"), TAXONOMY, "llama3.2", None)
    b = make_key(_record(content_snippet="goodbye"), TAXONOMY, "llama3.2", None)

    assert a != b


def test_different_taxonomy_changes_the_key():
    a = make_key(_record(), TAXONOMY, "llama3.2", None)
    b = make_key(_record(), {"Documents/Invoices": "receipts"}, "llama3.2", None)

    assert a != b


def test_different_model_changes_the_key():
    a = make_key(_record(), TAXONOMY, "llama3.2", None)
    b = make_key(_record(), TAXONOMY, "qwen2.5", None)

    assert a != b


def test_different_prompt_version_changes_the_key(monkeypatch):
    # without this, editing a prompt template's wording would silently keep
    # serving cached answers generated under the old wording forever - none
    # of the other key inputs change just because the prompt text did
    import siftr.storage.cache as cache_module

    monkeypatch.setattr(cache_module, "PROMPT_VERSION", "version-a")
    a = make_key(_record(), TAXONOMY, "llama3.2", None)
    monkeypatch.setattr(cache_module, "PROMPT_VERSION", "version-b")
    b = make_key(_record(), TAXONOMY, "llama3.2", None)

    assert a != b


def test_different_vision_model_changes_the_key():
    a = make_key(_record(), TAXONOMY, "llama3.2", None)
    b = make_key(_record(), TAXONOMY, "llama3.2", "llava:7b")

    assert a != b


def test_suggest_filenames_text_changes_the_key_for_an_eligible_file():
    # _record() defaults to "photo.jpg" with no vision_model, so it takes
    # the text path - eligible for a suggested rename via the text flag
    a = make_key(_record(), TAXONOMY, "llama3.2", None, suggest_filenames_text=False)
    b = make_key(_record(), TAXONOMY, "llama3.2", None, suggest_filenames_text=True)

    assert a != b


def test_suggest_filenames_vision_changes_the_key_when_the_record_takes_the_vision_path():
    # a "vision_model" is set and the record has no content_snippet, so
    # wants_vision_classification() routes it through vision - the vision
    # flag is the one that should matter here, not the text flag
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    a = make_key(record, TAXONOMY, "llama3.2", "llava:7b", suggest_filenames_vision=False)
    b = make_key(record, TAXONOMY, "llama3.2", "llava:7b", suggest_filenames_vision=True)

    assert a != b


def test_suggest_filenames_text_does_not_affect_a_record_that_takes_the_vision_path():
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    a = make_key(record, TAXONOMY, "llama3.2", "llava:7b", suggest_filenames_text=False)
    b = make_key(record, TAXONOMY, "llama3.2", "llava:7b", suggest_filenames_text=True)

    assert a == b


def test_flag_handwriting_changes_the_key_when_the_record_takes_the_vision_path():
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    a = make_key(record, TAXONOMY, "llama3.2", "llava:7b", flag_handwriting=False)
    b = make_key(record, TAXONOMY, "llama3.2", "llava:7b", flag_handwriting=True)

    assert a != b


def test_flag_handwriting_does_not_change_the_key_for_a_text_classified_record():
    # no vision_model configured - "photo.jpg" takes the text path, where
    # handwriting detection can never fire, so the flag must be irrelevant
    a = make_key(_record(), TAXONOMY, "llama3.2", None, flag_handwriting=False)
    b = make_key(_record(), TAXONOMY, "llama3.2", None, flag_handwriting=True)

    assert a == b


def test_suggest_filenames_does_not_change_the_key_for_source_code():
    # a code file is never asked regardless of either flag, so toggling
    # them must not invalidate cache entries the flags never actually affect
    a = make_key(_record("script.py"), TAXONOMY, "llama3.2", None, suggest_filenames_text=False)
    b = make_key(_record("script.py"), TAXONOMY, "llama3.2", None, suggest_filenames_text=True)

    assert a == b


def test_suggestion_with_a_suggested_filename_round_trips_through_the_cache(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    suggestion = _suggestion(suggested_filename="Acme Invoice 4471")

    cache.put("key1", suggestion)

    assert cache.get("key1").suggested_filename == "Acme Invoice 4471"


# --- CachingClassifier -------------------------------------------------------


class _CountingClassifier(Classifier):
    def __init__(self, suggestion: Suggestion):
        self.suggestion = suggestion
        self.calls = 0

    def classify(self, record, taxonomy):
        self.calls += 1
        return self.suggestion

    def check_ready(self):
        self.ready_checked = True


def test_cache_miss_calls_inner_and_stores_result(tmp_path: Path):
    inner = _CountingClassifier(_suggestion(confidence=0.9))
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    classifier = CachingClassifier(inner, cache, "llama3.2")

    suggestion = classifier.classify(_record(), TAXONOMY)

    assert suggestion == _suggestion(confidence=0.9)
    assert inner.calls == 1
    assert cache.get(make_key(_record(), TAXONOMY, "llama3.2", None)) == _suggestion(confidence=0.9)


def test_cache_hit_skips_the_inner_classifier(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    cache.put(make_key(_record(), TAXONOMY, "llama3.2", None), _suggestion(reason="cached answer"))
    inner = _CountingClassifier(_suggestion(reason="should not be called"))
    classifier = CachingClassifier(inner, cache, "llama3.2")

    suggestion = classifier.classify(_record(), TAXONOMY)

    assert suggestion.reason == "cached answer"
    assert inner.calls == 0


def test_zero_confidence_result_is_never_cached(tmp_path: Path):
    inner = _CountingClassifier(_suggestion(category="Unsorted", confidence=0.0, reason="ollama classification failed"))
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    classifier = CachingClassifier(inner, cache, "llama3.2")

    classifier.classify(_record(), TAXONOMY)
    classifier.classify(_record(), TAXONOMY)

    assert inner.calls == 2  # never cached, so the second call hit the inner classifier again


def test_check_ready_delegates_to_the_inner_classifier(tmp_path: Path):
    inner = _CountingClassifier(_suggestion())
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    classifier = CachingClassifier(inner, cache, "llama3.2")

    classifier.check_ready()

    assert inner.ready_checked is True


def test_caching_classifier_passes_suggest_filenames_text_into_the_cache_key(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    inner = _CountingClassifier(_suggestion())
    without_rename = CachingClassifier(inner, cache, "llama3.2", suggest_filenames_text=False)
    with_rename = CachingClassifier(inner, cache, "llama3.2", suggest_filenames_text=True)

    without_rename.classify(_record(), TAXONOMY)  # "photo.jpg" - eligible for rename
    with_rename.classify(_record(), TAXONOMY)

    assert inner.calls == 2  # different keys, so both were genuine cache misses


def test_caching_classifier_passes_suggest_filenames_vision_into_the_cache_key(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    inner = _CountingClassifier(_suggestion())
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    without_rename = CachingClassifier(inner, cache, "llama3.2", "llava:7b", suggest_filenames_vision=False)
    with_rename = CachingClassifier(inner, cache, "llama3.2", "llava:7b", suggest_filenames_vision=True)

    without_rename.classify(record, TAXONOMY)
    with_rename.classify(record, TAXONOMY)

    assert inner.calls == 2  # different keys, so both were genuine cache misses


def test_caching_classifier_passes_flag_handwriting_into_the_cache_key(tmp_path: Path):
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    inner = _CountingClassifier(_suggestion())
    record = _record(content_snippet=None, page_image=b"\xff\xd8fake")
    without_flag = CachingClassifier(inner, cache, "llama3.2", "llava:7b", flag_handwriting=False)
    with_flag = CachingClassifier(inner, cache, "llama3.2", "llava:7b", flag_handwriting=True)

    without_flag.classify(record, TAXONOMY)
    with_flag.classify(record, TAXONOMY)

    assert inner.calls == 2  # different keys, so both were genuine cache misses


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
