"""Cache extractor.py's enrichment results across runs, so re-scanning an
unchanged file skips re-parsing its PDF text, re-reading its EXIF tags, or
re-rendering a scanned page - exactly the repeat work a taxonomy-iteration
session (classify, adjust the taxonomy, classify again) does over and over
on the same files.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from siftr.core import extractor
from siftr.storage.jsonl import KeyedJsonlStore
from siftr.models import FileRecord




class ExtractionCache:
    """Keyed store of extractor.py results - what turns "re-scan an
    unchanged file" into a dict lookup instead of re-parsing its PDF text,
    re-reading its EXIF, or re-rendering a scanned page.

    Durability, locking and compaction all come from KeyedJsonlStore (see
    storage/jsonl.py); everything below is just this cache's own encoding,
    notably the base64 round-trip for a rendered page image.
    """

    def __init__(self, path: Path):
        self._store = KeyedJsonlStore(path)

    @property
    def path(self) -> Path:
        return self._store.path

    def compact(self) -> None:
        self._store.compact()

    def get(self, key: str) -> dict | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        return {
            "content_snippet": entry["content_snippet"],
            "exif": entry["exif"],
            "page_image": base64.b64decode(entry["page_image"]) if entry["page_image"] else None,
        }

    def put(self, key: str, content_snippet: str | None, exif: dict | None, page_image: bytes | None) -> None:
        self._store.put(
            key,
            {
                "key": key,
                "content_snippet": content_snippet,
                "exif": exif,
                "page_image": base64.b64encode(page_image).decode("ascii") if page_image else None,
            },
        )


def make_key(record: FileRecord) -> str:
    # filename+extension+size+mtime as a proxy for "this file is unchanged"
    # - the same tradeoff make/rsync/etc. make. Deliberately not keyed on
    # the absolute path, so a backup copy and its live original
    # (byte-identical, different location) share a hit.
    #
    # Plus content_sample, because those four fields alone are not actually
    # an identity: two genuinely different files match on all of them
    # routinely (`cp -p`, `tar -x`, `rsync -t`, two project folders under
    # one watch dir), and this cache feeds the classifier - so a collision
    # meant file B being classified from file A's extracted text, then
    # filed on a plausible-looking reason that was about a different file.
    # See scanner._content_sample for why it's a bounded slice rather than
    # the whole file (still cheap) or the path (still location-independent).
    parts = {
        "filename": record.path.name,
        "extension": record.extension,
        "size_bytes": record.size_bytes,
        "modified_at": record.modified_at.isoformat(),
        "content_sample": record.content_sample,
    }
    blob = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cached_enrich(record: FileRecord, cache: ExtractionCache) -> FileRecord:
    key = make_key(record)

    cached = cache.get(key)
    if cached is not None:
        return replace(record, **cached)

    enriched = extractor.enrich(record)
    cache.put(key, enriched.content_snippet, enriched.exif, enriched.page_image)
    return enriched
