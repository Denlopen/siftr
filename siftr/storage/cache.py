"""Cache classification results across runs, keyed by everything that can
change the answer - not by absolute path, so the same file classified from
two different locations (a backup copy and the live original, say) shares a
cache hit instead of paying for the same LLM call twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

from siftr.ai.prompts import PROMPT_VERSION
from siftr.core.classifier import (
    Classifier,
    Suggestion,
    wants_filename_suggestion,
    wants_vision_classification,
)
from siftr.models import FileRecord


class ClassificationCache:
    """Append-only JSONL store of classification results, same durability
    pattern as storage/journal.py: read-all-lines on load (last write for a
    key wins), append (not rewrite) on a new entry.

    get()/put() are called from multiple threads at once now that
    planner.py classifies records concurrently, so both take a lock around
    the shared in-memory dict and the file append - without it, two threads
    writing at the same instant could interleave partial JSON lines and
    corrupt the file, not just race on which value wins.
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = self._read_all()

    def get(self, key: str) -> Suggestion | None:
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return None
        return Suggestion(
            category=entry["category"],
            destination_subpath=entry["destination_subpath"],
            confidence=entry["confidence"],
            reason=entry["reason"],
            suggested_filename=entry.get("suggested_filename"),
        )

    def put(self, key: str, suggestion: Suggestion) -> None:
        entry = {
            "key": key,
            "category": suggestion.category,
            "destination_subpath": suggestion.destination_subpath,
            "confidence": suggestion.confidence,
            "reason": suggestion.reason,
            "suggested_filename": suggestion.suggested_filename,
        }
        with self._lock:
            self._entries[key] = entry
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def _read_all(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        entries: dict[str, dict] = {}
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                entries[entry["key"]] = entry
        return entries


def make_key(
    record: FileRecord,
    taxonomy: dict[str, str],
    model: str,
    vision_model: str | None,
    suggest_filenames_text: bool = False,
    suggest_filenames_vision: bool = False,
    flag_handwriting: bool = False,
) -> str:
    # Deliberately keyed on cheap metadata (name/extension/size/mtime) plus
    # whatever extractor.py already read (content_snippet, exif) - not on
    # the file's absolute path (so the same file classified from two
    # different locations shares a hit) and not on a full content hash
    # (reading and hashing every file's bytes just to check the cache would
    # undercut the whole point of caching). Also keyed on whether a rename
    # was actually requested *for this file* (not just the raw config flags)
    # - a code file is never asked regardless of either flag, and a text-
    # classified file is never affected by suggest_filenames_vision (or
    # vice versa), so toggling a flag that was never relevant to this
    # record must not invalidate its cache entry. flag_handwriting is
    # similarly only relevant on the vision path - it can never fire for a
    # text-classified record, so it's only included in the key there. Also
    # keyed on prompts.PROMPT_VERSION - none of the inputs above change when
    # a prompt template's wording changes, so without this a prompt edit
    # would silently keep serving pre-edit cached answers indefinitely.
    will_use_vision = wants_vision_classification(record, vision_model)
    suggest_filenames = suggest_filenames_vision if will_use_vision else suggest_filenames_text
    parts = {
        "filename": record.path.name,
        "extension": record.extension,
        "size_bytes": record.size_bytes,
        "modified_at": record.modified_at.isoformat(),
        "content_snippet": record.content_snippet,
        "exif": record.exif,
        "taxonomy": sorted(taxonomy.items()),
        "model": model,
        "vision_model": vision_model,
        "want_rename": wants_filename_suggestion(record, suggest_filenames),
        "flag_handwriting": flag_handwriting if will_use_vision else False,
        "prompt_version": PROMPT_VERSION,
    }
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachingClassifier(Classifier):
    """Wraps another Classifier, skipping it entirely on a cache hit.

    Only successful, non-zero-confidence results are cached. A confidence-
    0.0 Suggestion is indistinguishable here from a technical failure
    (Ollama unreachable, malformed response) rather than a genuine "nothing
    fits" answer, and neither is worth reusing: a real failure should be
    retried next run, not remembered forever, and a below-threshold result
    never becomes an approved proposal either way.
    """

    def __init__(
        self,
        inner: Classifier,
        cache: ClassificationCache,
        model: str,
        vision_model: str | None = None,
        suggest_filenames_text: bool = False,
        suggest_filenames_vision: bool = False,
        flag_handwriting: bool = False,
    ):
        self.inner = inner
        self.cache = cache
        self.model = model
        self.vision_model = vision_model
        self.suggest_filenames_text = suggest_filenames_text
        self.suggest_filenames_vision = suggest_filenames_vision
        self.flag_handwriting = flag_handwriting

    def check_ready(self) -> None:
        self.inner.check_ready()

    def disambiguate_filenames(
        self, record_a: FileRecord, record_b: FileRecord
    ) -> tuple[str | None, str | None]:
        # Not cached - a same-batch destination collision is rare enough
        # that caching this adds complexity (a new key scheme for a pair of
        # records) for negligible savings, unlike classify() which runs once
        # per file, every run.
        return self.inner.disambiguate_filenames(record_a, record_b)

    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        key = make_key(
            record,
            taxonomy,
            self.model,
            self.vision_model,
            self.suggest_filenames_text,
            self.suggest_filenames_vision,
            self.flag_handwriting,
        )

        cached = self.cache.get(key)
        if cached is not None:
            return cached

        suggestion = self.inner.classify(record, taxonomy)
        if suggestion.confidence > 0.0:
            self.cache.put(key, suggestion)
        return suggestion
