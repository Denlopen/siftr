"""Shared data shapes passed between every stage of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class FileRecord:
    """One file found by the scanner, enriched by the extractor."""

    path: Path
    size_bytes: int
    modified_at: datetime
    extension: str
    mime_type: str | None = None
    content_snippet: str | None = None   # short text excerpt, if applicable
    exif: dict | None = None             # image metadata, if applicable
    page_image: bytes | None = None      # rendered first page, for a text-less (scanned) PDF
    content_sample: str | None = None    # hash of a bounded slice of the real
        # bytes - what makes two same-named, same-sized, same-mtime files
        # distinguishable to the caches. See scanner.build_record().


@dataclass
class Proposal:
    """A single suggested move, before or after user approval."""

    source: Path
    destination: Path
    category: str
    reason: str
    confidence: float

    approved: bool | None = None   # None = undecided, set by the interface
    edited_destination: Path | None = None
    duplicate_note: str | None = None  # best-effort "this might be the same
        # document as X" heads-up from planner.py - never changes category
        # or destination on its own, purely informational for the reviewer
    content_snippet: str | None = None  # carried from the FileRecord so a
        # later [e]dit correction (see CorrectionLog) has real content to
        # log alongside it, without the interface needing its own lookup

    @property
    def final_destination(self) -> Path:
        return self.edited_destination or self.destination


@dataclass
class ActionLogEntry:
    """One executed move, enough info to reverse it."""

    source: Path
    destination: Path
    timestamp: datetime
    batch_id: str
    reverted: bool = False


@dataclass
class Plan:
    """A full batch of proposals from one run, ready for review."""

    batch_id: str
    created_at: datetime
    proposals: list[Proposal] = field(default_factory=list)
    failures: list[tuple[str, str]] = field(default_factory=list)  # (filename, reason) -
        # files that hit a genuine technical classification error (Ollama
        # unreachable, timed out, malformed response), not just "nothing in
        # the taxonomy fit confidently enough". See classifier.Suggestion.failed.


@dataclass
class BatchSummary:
    """One row of `siftr undo --list` - enough to recognize and reference a
    past batch without grepping the raw journal for its id."""

    batch_id: str
    timestamp: datetime  # of the batch's first journaled entry
    file_count: int
    reverted_count: int


@dataclass
class Correction:
    """One [e]dit during review that changed which taxonomy category a file
    landed in - logged so a pattern across several corrections can surface
    later (see `siftr corrections`), never read back into classification
    automatically. A human decides what, if anything, to do about a
    recurring pattern - same as every other model-facing decision here."""

    original_category: str
    corrected_category: str
    content_snippet: str | None
    timestamp: datetime


@dataclass
class DismissedFile:
    """One file explicitly rejected [n]o during review - see
    storage/dismissed.py for why this keeps it from being re-proposed on
    every future run."""

    key: str  # same content-identity hash shape as extraction_cache.make_key()
    source_name: str  # human-readable only, for a future listing command
    category: str  # what it was proposed as, for context
    timestamp: datetime
