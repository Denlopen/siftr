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
import os
import threading
from dataclasses import replace
from pathlib import Path

from siftr.core import extractor
from siftr.models import FileRecord


class ExtractionCache:
    """Append-only JSONL store, same durability/thread-safety pattern as
    storage/cache.py and storage/journal.py: read-all-lines on load (last
    write for a key wins), append (not rewrite) on a new entry, a lock
    around the shared dict and file append."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = self._read_all()

    def get(self, key: str) -> dict | None:
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return None
        return {
            "content_snippet": entry["content_snippet"],
            "exif": entry["exif"],
            "page_image": base64.b64decode(entry["page_image"]) if entry["page_image"] else None,
        }

    def put(self, key: str, content_snippet: str | None, exif: dict | None, page_image: bytes | None) -> None:
        entry = {
            "key": key,
            "content_snippet": content_snippet,
            "exif": exif,
            "page_image": base64.b64encode(page_image).decode("ascii") if page_image else None,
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


def make_key(record: FileRecord) -> str:
    # filename+extension+size+mtime as a proxy for "this file is unchanged"
    # - the same tradeoff make/rsync/etc. make: verifying against real
    # content would mean reading the file, which defeats the point of a
    # cache that exists specifically to avoid reading it. Deliberately not
    # keyed on the absolute path, so a backup copy and its live original
    # (byte-identical, different location) share a hit.
    parts = {
        "filename": record.path.name,
        "extension": record.extension,
        "size_bytes": record.size_bytes,
        "modified_at": record.modified_at.isoformat(),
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
