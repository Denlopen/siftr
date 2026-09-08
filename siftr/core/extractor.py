"""Enrich FileRecords with a small, cheap content signal.

Kept deliberately shallow: a capped text snippet (or a handful of EXIF
tags), never the full file. RuleBasedClassifier ignores this entirely and
works on filename/extension alone - it only matters once OllamaClassifier is
reading these snippets to disambiguate files an extension can't (e.g. is
this .pdf an invoice or a contract? is this .jpg an actual photo or a
downloaded image with no camera behind it?).
"""

from __future__ import annotations

import io
import logging
import tarfile
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

import exifread
import pymupdf
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader

from siftr.models import FileRecord

# exifread logs a warning (via the stdlib logging module, printed to stderr
# with no handler configured) for every file its own format-sniffing can't
# recognize, e.g. a .jpg that isn't actually a JPEG. That's not our failure
# to report - _extract_jpeg_exif already degrades to None for exactly this
# case, same as a corrupted PDF - so keep it quiet rather than spamming the
# terminal for every unrelated file in a watch dir.
logging.getLogger("exifread").setLevel(logging.ERROR)

_log = logging.getLogger(__name__)

# Most identifying content (invoice number, letterhead, contract title)
# sits near the top of a document - reading further rarely changes a
# classification but slows down every file and bloats the LLM prompt.
SNIPPET_MAX_PAGES = 3
SNIPPET_MAX_CHARS = 1500

# Read a generous byte budget rather than the whole file before capping to
# SNIPPET_MAX_CHARS - a source file living in a scanned folder could be
# arbitrarily large (a vendored bundle, a data file with a misleading
# extension), and this extractor has no business loading all of it into
# memory just to keep the first 1500 characters.
_CODE_SNIPPET_READ_BYTES = SNIPPET_MAX_CHARS * 4

_CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".kt",
    ".c", ".h", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift", ".sh",
}

# A handful of genuinely identifying EXIF tags, not the dozens exifread can
# return - enough to tell "an actual camera photo" from "a downloaded image
# with no camera behind it" without bloating the LLM prompt.
_EXIF_TAGS_OF_INTEREST = {
    "EXIF DateTimeOriginal": "date_taken",
    "Image DateTime": "date_taken",
    "Image Make": "camera_make",
    "Image Model": "camera_model",
}

# Low enough to stay a "cheap" signal (a rendered receipt-sized page lands
# around 15-50KB) - a vision model doesn't need print resolution to read a
# scanned document, and get_pixmap(dpi=...) downsamples regardless of
# however high-res the original scan actually was.
_PAGE_IMAGE_DPI = 100
_PAGE_IMAGE_JPEG_QUALITY = 70

# How many entry names to list verbatim in an archive's snippet - just
# enough for a classifier to recognize "these are photos" or "this is a
# source tree" without listing out a thousand-file zip.
_ARCHIVE_SAMPLE_NAMES = 30

# How many image entries to actually read EXIF from - a generic camera
# filename ("IMG_3835.HEIC") carries almost no real signal, but real EXIF
# (date taken, camera make/model) does; a small sample is enough evidence
# without reading every photo in a large archive.
_ARCHIVE_EXIF_SAMPLE_SIZE = 3
_ARCHIVE_EXIF_EXTENSIONS = {".jpg", ".jpeg", ".heic"}

# How many rows to read from a spreadsheet's first sheet - enough to
# recognize what the data actually is (column headers, a handful of real
# rows) without reading a sheet with tens of thousands of rows in full.
_XLSX_SNIPPET_MAX_ROWS = 30


def enrich(record: FileRecord) -> FileRecord:
    """Never raises. Every signal here is optional - a file that yields
    nothing just gets filename-only classification, which is a normal
    outcome, not an error.

    That contract needs enforcing rather than assuming: callers run this in
    a bare list comprehension over a whole scan, so anything escaping one
    file takes the entire run's work with it. The individual extractors
    below each catch what they can name, and _safely catches what they
    can't - these are third-party parsers walking untrusted, frequently
    half-downloaded file structure, and their real exception surface is
    "anything".
    """
    updates: dict = {}

    snippet_extractor = _SNIPPET_EXTRACTORS.get(record.extension)
    if snippet_extractor is not None:
        snippet = _safely(snippet_extractor, record.path)
        if snippet:
            updates["content_snippet"] = snippet[:SNIPPET_MAX_CHARS]

    exif_extractor = _EXIF_EXTRACTORS.get(record.extension)
    if exif_extractor is not None:
        exif = _safely(exif_extractor, record.path)
        if exif:
            updates["exif"] = exif

    if record.extension == ".pdf" and "content_snippet" not in updates:
        # No text layer - likely a scan (a receipt, a signed paper contract
        # photographed and saved as PDF). Render the first page as an image
        # instead, so a vision-capable classifier still has something to
        # read - a filename like "IMG_4471.pdf" alone tells it nothing.
        page_image = _safely(_render_first_page, record.path)
        if page_image:
            updates["page_image"] = page_image

    if not updates:
        return record

    return replace(record, **updates)


def _safely(extract, path: Path):
    try:
        return extract(path)
    except Exception:
        _log.warning("could not read %s for extra classification signal - using its filename only", path)
        return None


def _extract_pdf_snippet(path: Path) -> str | None:
    try:
        reader = PdfReader(path)

        if reader.is_encrypted:
            # Most "encrypted" PDFs in the wild only restrict printing/editing
            # via an owner password and open with an empty user password - try
            # that before giving up. A real user password we have no way to
            # supply, so fall back rather than fail the whole run.
            decrypted = reader.decrypt("")
            if not decrypted:
                return None

        pages = []
        for page in reader.pages[:SNIPPET_MAX_PAGES]:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                # pypdf can raise on a malformed content stream in one page;
                # skip that page rather than losing the whole document's signal.
                continue
    except Exception:
        # Deliberately broader than (PdfReadError, OSError) alone - verified
        # directly that a malformed /Encrypt trailer reference (pointing at
        # a nonexistent object) raises a bare AttributeError from *inside*
        # PdfReader's own constructor, not PdfReadError, and pypdf doesn't
        # document a narrower exception surface than "anything can happen"
        # once it's parsing untrusted, possibly-corrupted file structure.
        # Not our problem to fix, just fall back to filename-only
        # classification - and critically, never let one malformed PDF
        # crash every other file in the same scanned batch (enrich() runs
        # in a plain list comprehension with no per-file isolation).
        return None

    text = "\n".join(pages).strip()
    return text or None  # empty string means a scanned/image-only PDF


def _extract_docx_snippet(path: Path) -> str | None:
    try:
        document = Document(path)
    except Exception:
        # Deliberately broader than this library's own documented errors.
        # A file that IS a valid zip but whose XML is malformed - a
        # half-finished download, or something else renamed .docx -
        # surfaces as lxml's XMLSyntaxError from inside python-docx's
        # constructor, which no narrower catch covers (verified: it took
        # down the whole scan). The body below is already guarded this way
        # for the same reason; the constructor needed it too.
        # Not a real .docx (corrupted, mid-download, or actually the old
        # binary .doc format wearing a .docx extension - a .docx is really
        # just a zip archive, and a non-zip file raises BadZipFile before
        # python-docx even gets to its own "not a package" check) - same
        # fallback as a corrupted PDF: filename-only classification, not
        # our problem to fix.
        return None

    try:
        text = "\n".join(p.text for p in document.paragraphs).strip()
    except Exception:
        # Same class of gap proven on the PDF path: a .docx that *opens*
        # successfully (valid zip, valid package) can still have malformed
        # XML in a specific paragraph that python-docx doesn't document a
        # narrow exception for - never let one bad file crash every other
        # file in the same scanned batch.
        return None
    return text or None  # empty string means no extractable text (e.g. an image-only doc)


def _extract_pptx_snippet(path: Path) -> str | None:
    try:
        presentation = Presentation(path)
    except Exception:
        # Deliberately broader than this library's own documented errors.
        # A file that IS a valid zip but whose XML is malformed - a
        # half-finished download, or something else renamed .pptx -
        # surfaces as lxml's XMLSyntaxError from inside python-pptx's
        # constructor, which no narrower catch covers (verified: it took
        # down the whole scan). The body below is already guarded this way
        # for the same reason; the constructor needed it too.
        # Not a real .pptx (corrupted, mid-download, or the old binary .ppt
        # format wearing a .pptx extension - same zip-based format as
        # .docx, same fallback: filename-only classification.
        return None

    try:
        lines = []
        for slide in presentation.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    text = shape.text_frame.text.strip()
                    if text:
                        lines.append(text)
    except Exception:
        # Same class of gap proven on the PDF path: a .pptx that *opens*
        # successfully can still have malformed content deeper in a slide
        # that python-pptx doesn't document a narrow exception for - never
        # let one bad file crash every other file in the same scanned batch.
        return None

    return "\n".join(lines) or None  # empty means no extractable text (e.g. all-image slides)


def _extract_xlsx_snippet(path: Path) -> str | None:
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except Exception:
        # Deliberately broader than this library's own documented errors.
        # A file that IS a valid zip but whose XML is malformed - a
        # half-finished download, or something else renamed .xlsx -
        # surfaces as lxml's XMLSyntaxError from inside openpyxl's
        # constructor, which no narrower catch covers (verified: it took
        # down the whole scan). The body below is already guarded this way
        # for the same reason; the constructor needed it too.
        # Not a real .xlsx (corrupted, mid-download, or the old binary .xls
        # format wearing a .xlsx extension - same zip-based format as
        # .docx/.pptx, same fallback: filename-only classification.
        return None

    try:
        sheet = workbook.active
        if sheet is None:
            return None
        lines = []
        for row in sheet.iter_rows(max_row=_XLSX_SNIPPET_MAX_ROWS, values_only=True):
            cells = [str(value) for value in row if value is not None]
            if cells:
                lines.append(", ".join(cells))
        return "\n".join(lines) or None  # empty means a blank sheet
    except Exception:
        # Same class of gap proven on the PDF path: a .xlsx that *opens*
        # successfully can still have malformed content in a specific cell
        # or row that openpyxl doesn't document a narrow exception for -
        # never let one bad file crash every other file in the same
        # scanned batch. (The original bare `finally` here still ran
        # workbook.close() on any exception, but never stopped one from
        # propagating - that's the actual gap.)
        return None
    finally:
        workbook.close()


def _extract_zip_snippet(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as zf:
            entries = [n for n in zf.namelist() if not n.endswith("/")]  # dirs carry no content
            if not entries:
                return None
            exif_summary = _sample_archive_exif(entries, zf.read, lambda name: zf.getinfo(name).file_size)
    except (BadZipFile, OSError):
        # Corrupted, mid-download, or password-protected in a way that
        # blocks even reading the listing - not our problem to fix, just
        # fall back to RuleBasedClassifier's plain extension rule.
        return None
    return _archive_listing_snippet(entries, exif_summary)


def _extract_tar_snippet(path: Path) -> str | None:
    try:
        with tarfile.open(path) as tf:
            members = {m.name: m for m in tf.getmembers() if m.isfile()}
            entries = list(members)
            if not entries:
                return None
            exif_summary = _sample_archive_exif(
                entries, lambda name: tf.extractfile(name).read(), lambda name: members[name].size
            )
    except (tarfile.TarError, OSError):
        return None
    return _archive_listing_snippet(entries, exif_summary)


# A real camera photo (even a high-res JPEG/HEIC) is essentially never
# anywhere close to this - generous on purpose, this exists purely as a
# ceiling against a maliciously crafted entry (a classic zip/tar-bomb: a
# tiny compressed size decompressing to an enormous one) rather than a
# realistic limit on genuine photos. Verified directly: an 80KB compressed
# zip entry decompressing to 80MB spiked process memory by 161MB when read
# with no size check at all - entirely plausible to arrive as an ordinary-
# looking download, no user action beyond having it in the watched folder.
_ARCHIVE_EXIF_MAX_ENTRY_BYTES = 50 * 1024 * 1024


def _sample_archive_exif(entries: list[str], read_entry, entry_size) -> str | None:
    # A cheap extra signal specifically for photo-heavy archives: a generic
    # camera filename ("IMG_3835.HEIC") tells a classifier almost nothing,
    # but real EXIF from even a couple of sample entries (date taken,
    # camera make/model) is much stronger evidence that this is an actual
    # personal photo collection, not "images" in some other generic sense.
    # Read fully into memory and discarded immediately - never written to
    # disk, and capped at a small sample so this stays cheap even for a
    # thousand-photo archive.
    candidates = [n for n in entries if Path(n).suffix.lower() in _ARCHIVE_EXIF_EXTENSIONS]
    for name in candidates[:_ARCHIVE_EXIF_SAMPLE_SIZE]:
        try:
            if entry_size(name) > _ARCHIVE_EXIF_MAX_ENTRY_BYTES:
                # Never read a suspiciously huge "photo" entry into memory
                # just to sample its EXIF - skip it and move on to the next
                # candidate rather than refusing the whole archive.
                continue
            data = read_entry(name)
            if not data:
                continue
            tags = exifread.process_file(io.BytesIO(data), details=False)
        except Exception:
            # Broad on purpose: a password-protected zip raises RuntimeError
            # (not OSError) from read(), and a corrupt member can fail
            # anywhere inside the decompressor or the EXIF parser. This is
            # an optional bonus signal on a *sample* of entries - skipping
            # one must never cost the archive's listing, let alone the run.
            continue
        exif = {
            friendly_name: str(tags[tag_name])
            for tag_name, friendly_name in _EXIF_TAGS_OF_INTEREST.items()
            if tag_name in tags
        }
        if exif:
            exif_line = ", ".join(f"{key}={value}" for key, value in exif.items())
            return f"Sample photo EXIF ({Path(name).name}): {exif_line}."
    return None


def _archive_listing_snippet(entries: list[str], exif_summary: str | None = None) -> str | None:
    # A cheap peek at what's actually inside - listing entry names costs
    # nothing close to what extracting or reading file contents would, and
    # it's enough to tell "this .zip is a photo dump" from "this .zip is a
    # source repo" without ever writing anything to disk. Never a guarantee
    # of what's inside (a renamed file lies about its own extension just as
    # easily inside an archive as outside one), just a better signal than
    # the filename alone.
    extension_counts = Counter(Path(n).suffix.lower() or "(no extension)" for n in entries)
    composition = ", ".join(f"{count} {ext}" for ext, count in extension_counts.most_common(10))
    sample = ", ".join(Path(n).name for n in entries[:_ARCHIVE_SAMPLE_NAMES])
    base = f"Archive contains {len(entries)} files: {composition}. Sample names: {sample}"
    return f"{base} {exif_summary}" if exif_summary else base


def _extract_code_snippet(path: Path) -> str | None:
    try:
        with path.open("rb") as f:
            raw = f.read(_CODE_SNIPPET_READ_BYTES)
    except OSError:
        return None

    text = raw.decode("utf-8", errors="replace").strip()
    return text or None


def _extract_jpeg_exif(path: Path) -> dict | None:
    try:
        with path.open("rb") as f:
            tags = exifread.process_file(f, details=False)
    except OSError:
        return None

    # exifread never raises on content it can't parse (a non-JPEG file with
    # a misleading extension, a truncated download) - it just returns {},
    # same shape as "no EXIF present". Either way there's nothing to enrich.
    exif = {
        friendly_name: str(tags[tag_name])
        for tag_name, friendly_name in _EXIF_TAGS_OF_INTEREST.items()
        if tag_name in tags
    }
    return exif or None


def _render_first_page(path: Path) -> bytes | None:
    try:
        doc = pymupdf.open(path)
    except (RuntimeError, OSError):
        # pymupdf doesn't document a narrower exception type for a corrupted
        # or unreadable file (its own errors - FileDataError, EmptyFileError,
        # FileNotFoundError - all derive from RuntimeError) - same fallback
        # as a corrupted PDF in _extract_pdf_snippet: not our problem to fix.
        return None

    try:
        if doc.page_count == 0:
            return None
        pixmap = doc[0].get_pixmap(dpi=_PAGE_IMAGE_DPI)
        return pixmap.tobytes(output="jpg", jpg_quality=_PAGE_IMAGE_JPEG_QUALITY)
    except RuntimeError:
        return None
    finally:
        doc.close()


_SNIPPET_EXTRACTORS = {".pdf": _extract_pdf_snippet, ".docx": _extract_docx_snippet, ".pptx": _extract_pptx_snippet}
_SNIPPET_EXTRACTORS.update({ext: _extract_code_snippet for ext in _CODE_EXTENSIONS})
# .csv is plain text just like a source file - same reader, no CSV-specific
# parsing needed for a "what is this file about" signal.
_SNIPPET_EXTRACTORS[".csv"] = _extract_code_snippet
_SNIPPET_EXTRACTORS[".xlsx"] = _extract_xlsx_snippet
_SNIPPET_EXTRACTORS[".zip"] = _extract_zip_snippet
# .tar.gz / .tgz are handled by tarfile transparently; a bare .gz that isn't
# actually a tar (e.g. a compressed single log file) just raises TarError
# and falls back below, same as any other unreadable archive. .rar and .7z
# aren't covered - reading them needs a dependency this project doesn't
# already have, so those two extensions keep RuleBasedClassifier's plain
# "always Code/Archives" rule unchanged.
_SNIPPET_EXTRACTORS.update({ext: _extract_tar_snippet for ext in (".tar", ".gz", ".tgz")})

_EXIF_EXTRACTORS = {
    ".jpg": _extract_jpeg_exif,
    ".jpeg": _extract_jpeg_exif,
}
