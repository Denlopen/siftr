"""Walk configured directories and produce bare FileRecords (no content read yet)."""

from __future__ import annotations

import hashlib
import mimetypes
import os
from datetime import datetime
from fnmatch import fnmatch
from pathlib import Path

from siftr.models import FileRecord

# Roots siftr will never scan, even if a user's config points at them by
# mistake. This is a guardrail against misconfiguration, not a security
# boundary - it only checks the root you pass in, not every path an
# attacker-controlled config could name.
_FORBIDDEN_ROOTS = {
    Path(p)
    for p in (
        "/", "/etc", "/usr", "/bin", "/sbin", "/boot", "/sys", "/proc",
        "/var", "/lib", "/lib64", "/dev", "/root", "/System", "/Library",
    )
}

# "/" is a parent of literally every absolute path, so it can't be part of
# the ancestor check below (that would reject every root except "/" itself).
# It's still caught by the direct-equality check in _assert_safe_root.
_FORBIDDEN_ANCESTORS = _FORBIDDEN_ROOTS - {Path("/")}


class UnsafeScanRoot(Exception):
    """Raised when a configured watch_dir resolves to a protected system path."""


class WatchDirNotFound(Exception):
    """Raised when a configured watch_dir doesn't exist or isn't a directory
    (a typo, a moved/deleted folder, a mistakenly-configured file path).
    Without this, os.walk() on a missing root just silently yields nothing -
    indistinguishable from "this real, existing folder genuinely has
    nothing to organize", which would leave a misconfigured watch_dir
    invisible instead of reported."""


def scan(root: Path, ignore_patterns: list[str]) -> list[FileRecord]:
    root = root.expanduser().resolve()
    _assert_safe_root(root)
    if not root.is_dir():
        raise WatchDirNotFound(f"{root} does not exist or is not a directory")
    records: list[FileRecord] = []

    # followlinks=False (the default, made explicit here) so a symlink
    # inside the watch dir can't walk siftr out into somewhere it was never
    # pointed at, e.g. ~/Downloads/shortcut -> /etc.
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current_dir = Path(dirpath)
        relative_dir = current_dir.relative_to(root)

        # Prune in place so os.walk never descends into ignored dirs at all,
        # instead of walking them and filtering their files afterward.
        dirnames[:] = [
            d for d in dirnames
            if not _is_ignored(d, _relative_path(relative_dir, d), ignore_patterns, is_dir=True)
        ]

        for filename in filenames:
            if _is_ignored(filename, _relative_path(relative_dir, filename), ignore_patterns, is_dir=False):
                continue

            file_path = current_dir / filename
            try:
                records.append(build_record(file_path))
            except OSError:
                # File vanished or became unreadable between listdir() and
                # stat() (common in a live folder like Downloads) - skip it,
                # a scan is a snapshot, not a guarantee.
                continue

    return records


def _assert_safe_root(root: Path) -> None:
    if root in _FORBIDDEN_ROOTS or any(parent in _FORBIDDEN_ANCESTORS for parent in root.parents):
        raise UnsafeScanRoot(f"refusing to scan {root} - it is a protected system directory")


def _relative_path(relative_dir: Path, name: str) -> str:
    return (relative_dir / name).as_posix()


def _is_ignored(name: str, relative_path: str, patterns: list[str], is_dir: bool) -> bool:
    for pattern in patterns:
        dir_only = pattern.endswith("/**")
        if dir_only and not is_dir:
            continue  # directory-only pattern, never matches a file

        base = pattern[:-3] if dir_only else pattern

        if "/" in base:
            # Contains a path separator beyond the stripped "/**" suffix, so
            # it's anchored to the watch dir root (matches config/default.yaml's
            # documented "relative to each watch dir") rather than matched
            # against the bare name at any depth.
            if fnmatch(relative_path, base):
                return True
        elif fnmatch(name, base):
            return True
    return False


# Enough of a file to tell two documents apart without the cost scaling
# with file size: a 4GB disk image is sampled exactly as cheaply as a 200KB
# PDF. Head and tail rather than head alone because files from one
# generator (two PDFs from the same exporter, two archives from the same
# tool) can share a surprising amount of their opening bytes.
_SAMPLE_BYTES = 64 * 1024


def build_record(path: Path) -> FileRecord:
    """Public so callers with a single known file (e.g. `siftr taxonomy
    test`, or logging a dismissal) can build a FileRecord without walking a
    whole directory."""
    stat = path.stat()
    mime_type, _ = mimetypes.guess_type(path.name)
    return FileRecord(
        path=path,
        size_bytes=stat.st_size,
        modified_at=datetime.fromtimestamp(stat.st_mtime),
        extension=path.suffix.lower(),
        mime_type=mime_type,
        content_sample=_content_sample(path, stat.st_size),
    )


def _content_sample(path: Path, size_bytes: int) -> str | None:
    """Hash a bounded slice of the real bytes, for the caches to key on.

    Without this, "is this the same file?" was answered by name + size +
    mtime alone, and two genuinely different files answer that identically
    all the time - `cp -p`, `tar -x`, `rsync -t`, or simply two project
    folders under one watch dir. The consequence wasn't a wasted cache
    slot, it was file B being classified from file A's extracted text and
    filed on a reason the reviewer had no way to tell was about a
    different file.

    Deliberately still not the whole file: reading everything just to
    check a cache defeats the cache. Deliberately still not the path
    either, so a backup copy and its live original keep sharing a hit -
    that property is the reason this key ignores location in the first
    place.

    None when the bytes can't be read (vanished, no permission, a device
    node); callers treat that as "no extra signal", the same behavior as
    before this existed.
    """
    try:
        with path.open("rb") as f:
            head = f.read(_SAMPLE_BYTES)
            tail = b""
            if size_bytes > 2 * _SAMPLE_BYTES:
                # Below that, head already covers the whole file and the
                # extra seek would just re-read bytes we have.
                try:
                    f.seek(-_SAMPLE_BYTES, os.SEEK_END)
                    tail = f.read(_SAMPLE_BYTES)
                except OSError:
                    # Raced with a truncation, or an unseekable file - the
                    # head hash on its own is still better than nothing.
                    tail = b""
    except OSError:
        return None
    return hashlib.sha256(head + tail).hexdigest()
