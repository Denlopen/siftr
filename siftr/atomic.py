"""Write a whole file without ever leaving a half-written one behind.

Temp file in the same directory, fsync, then os.replace (atomic on POSIX
and Windows alike). Shared by config.py and storage/journal.py: both
rewrite a complete file in place, and both hold something painful or
impossible to reconstruct if a crash truncates it mid-write - your edited
taxonomy in one case, the entire undo history in the other.

Deliberately dependency-free and at the package root so config.py (which
imports nothing else from siftr) can use it without pointing at storage/.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    # Same directory as the target on purpose: os.replace() is only atomic
    # within one filesystem, so a temp file in /tmp would silently give up
    # the entire guarantee this function exists to provide.
    #
    # A *unique* temp name, not "<name>.tmp": two writers to one path
    # otherwise share a single scratch file, and each one's rename pulls
    # the ground out from under the other - measured at ~50% spurious
    # FileNotFoundError under two concurrent writers, with a real window
    # for one writer to publish the other's half-written bytes. That's not
    # hypothetical here: `siftr web` and `siftr run` are ordinary to have
    # open at the same time, and both compact the same caches.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        # mkstemp creates 0600. Carry over the real file's existing mode so
        # rewriting never quietly changes who can read it; a file we're
        # creating for the first time keeps the private default, which is
        # the right one for a journal or config full of personal paths.
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())  # the bytes reach the disk, not just the buffer
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        # Never leave the temp file lying next to the real one - a stray
        # scratch file looks like corruption to anyone reading the
        # directory later.
        tmp.unlink(missing_ok=True)
        raise


def _fsync_dir(directory: Path) -> None:
    # fsync on the file's own descriptor persists its contents but not the
    # rename that gave it its name - a crash right after os.replace() can
    # still lose that. Best-effort: opening a directory isn't permitted on
    # every platform (Windows raises), and there's nothing useful to do
    # about it where it isn't.
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
