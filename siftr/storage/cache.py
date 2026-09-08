"""Cache classification results across runs, keyed by everything that can
change the answer - not by absolute path, so the same file classified from
two different locations (a backup copy and the live original, say) shares a
cache hit instead of paying for the same LLM call twice.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from siftr.ai.prompts import PROMPT_VERSION
from siftr.core.classifier import Resolution, Resolver, Route, Strategy, Suggestion
from siftr.models import FileRecord
from siftr.storage.jsonl import KeyedJsonlStore




class ClassificationCache:
    """Keyed store of classification results, so an unchanged file never
    pays for the same LLM call twice.

    Durability, locking and compaction all come from KeyedJsonlStore (see
    storage/jsonl.py); everything below is just this cache's own encoding
    of a Suggestion.
    """

    def __init__(self, path: Path):
        self._store = KeyedJsonlStore(path)

    @property
    def path(self) -> Path:
        return self._store.path

    def compact(self) -> None:
        self._store.compact()

    def get(self, key: str) -> Suggestion | None:
        entry = self._store.get(key)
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
        self._store.put(
            key,
            {
                "key": key,
                "category": suggestion.category,
                "destination_subpath": suggestion.destination_subpath,
                "confidence": suggestion.confidence,
                "reason": suggestion.reason,
                "suggested_filename": suggestion.suggested_filename,
            },
        )


def make_key(
    record: FileRecord,
    taxonomy: dict[str, str],
    route: Route,
    model: str,
    vision_model: str | None,
) -> str:
    # Keyed on cheap metadata plus whatever extractor.py already read, not
    # on the file's absolute path (so the same file classified from two
    # different locations shares a hit) and not on a full content hash -
    # content_sample is a bounded slice, see scanner._content_sample.
    #
    # And keyed on the Route, which is the whole point: which model will be
    # asked, whether a rename was requested for this file, whether
    # handwriting will be asked about. Those used to be *predicted* here by
    # re-deriving what classify() would decide, and the prediction could be
    # wrong - an unreadable image made classify() fall back to text while
    # this key still said vision, so a text-derived answer got stored under
    # a vision key and served back later. The route is now decided once and
    # handed to both, so they cannot disagree.
    #
    # Also keyed on prompts.PROMPT_VERSION - none of the inputs above change
    # when a prompt template's wording changes, so without it a prompt edit
    # would silently keep serving pre-edit cached answers indefinitely.
    parts = {
        "filename": record.path.name,
        "extension": record.extension,
        "size_bytes": record.size_bytes,
        "modified_at": record.modified_at.isoformat(),
        "content_snippet": record.content_snippet,
        "content_sample": record.content_sample,
        "exif": record.exif,
        "taxonomy": sorted(taxonomy.items()),
        "model": model,
        "vision_model": vision_model,
        # The executing strategy only - not the whole strategy list, so
        # adding an unrelated custom rule doesn't invalidate every cached
        # LLM answer.
        "llm": (
            Strategy.VISION_LLM.value
            if Strategy.VISION_LLM in route.strategies
            else Strategy.TEXT_LLM.value
        ),
        "want_rename": route.wants_rename,
        "flag_handwriting": route.flag_handwriting,
        "prompt_version": PROMPT_VERSION,
    }
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachingResolver(Resolver):
    """Wraps the LLM resolver, skipping it entirely on a cache hit.

    Only successful, non-zero-confidence answers are cached. An abstention
    is never cached (a malformed response should be retried, not
    remembered), and neither is a technical failure - and a below-threshold
    result would never become an approved proposal anyway.
    """

    def __init__(
        self,
        inner: Resolver,
        cache: ClassificationCache,
        model: str,
        vision_model: str | None = None,
    ):
        self.inner = inner
        self.cache = cache
        self.model = model
        self.vision_model = vision_model

    def check_ready(self) -> None:
        self.inner.check_ready()

    def disambiguate_filenames(
        self, record_a: FileRecord, record_b: FileRecord
    ) -> tuple[str | None, str | None]:
        # Not cached - a same-batch destination collision is rare enough
        # that caching this adds complexity (a new key scheme for a pair of
        # records) for negligible savings, unlike resolve() which runs once
        # per file, every run.
        return self.inner.disambiguate_filenames(record_a, record_b)

    def resolve(self, record: FileRecord, taxonomy: dict[str, str], route: Route) -> Resolution:
        key = make_key(record, taxonomy, route, self.model, self.vision_model)

        cached = self.cache.get(key)
        if cached is not None:
            return cached

        outcome = self.inner.resolve(record, taxonomy, route)
        if isinstance(outcome, Suggestion) and outcome.confidence > 0.0:
            self.cache.put(key, outcome)
        return outcome
