import struct
import tarfile
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pytest
import pymupdf
from docx import Document
from openpyxl import Workbook
from pptx import Presentation
from pypdf import PdfReader, PdfWriter

import siftr.core.extractor as extractor_module
from siftr.core.extractor import SNIPPET_MAX_CHARS, SNIPPET_MAX_PAGES, enrich
from siftr.models import FileRecord


def _write_pdf(objects: dict[int, bytes]) -> bytes:
    """Assemble numbered PDF objects into a minimal but valid file: object
    table, xref table, trailer. Shared by every fixture builder below so
    tests exercise pypdf's real parser instead of a mock."""
    max_obj = max(objects)
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for i in range(1, max_obj + 1):
        offsets[i] = len(out)
        out += f"{i} 0 obj\n".encode() + objects[i] + b"\nendobj\n"
    xref_offset = len(out)
    out += f"xref\n0 {max_obj + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for i in range(1, max_obj + 1):
        out += f"{offsets[i]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {max_obj + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF".encode()
    return bytes(out)


def _minimal_pdf_bytes(text: str) -> bytes:
    content = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode("latin-1")
    return _write_pdf(
        {
            1: b"<< /Type /Catalog /Pages 2 0 R >>",
            2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            3: b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >>"
            b" /MediaBox [0 0 612 792] /Contents 5 0 R >>",
            4: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            5: b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        }
    )


def _minimal_multi_page_pdf_bytes(texts: list[str]) -> bytes:
    page_nums = [4 + 2 * i for i in range(len(texts))]
    content_nums = [n + 1 for n in page_nums]

    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{' '.join(f'{n} 0 R' for n in page_nums)}]"
        f" /Count {len(texts)} >>".encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for text, page_num, content_num in zip(texts, page_nums, content_nums):
        objects[page_num] = (
            f"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >>"
            f" /MediaBox [0 0 612 792] /Contents {content_num} 0 R >>"
        ).encode()
        content = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode("latin-1")
        objects[content_num] = (
            b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream"
        )
    return _write_pdf(objects)


def _minimal_blank_pdf_bytes() -> bytes:
    """A structurally valid PDF with an empty content stream - stands in
    for a scanned/image-only PDF that has no extractable text layer."""
    return _write_pdf(
        {
            1: b"<< /Type /Catalog /Pages 2 0 R >>",
            2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            3: b"<< /Type /Page /Parent 2 0 R /Resources << >> /MediaBox [0 0 612 792] /Contents 4 0 R >>",
            4: b"<< /Length 0 >>\nstream\n\nendstream",
        }
    )


def _minimal_jpeg_with_exif_bytes(tags: dict[int, str]) -> bytes:
    """Hand-build a minimal JPEG: SOI + one APP1/Exif segment (a real
    big-endian TIFF IFD of ASCII tags) + EOI. No image data at all - just
    enough real structure for exifread's actual parser to find and decode
    the tags, same spirit as _write_pdf() above."""
    items = sorted(tags.items())  # IFD entries must be in ascending tag order
    ifd_start = 8
    values_start = ifd_start + 2 + len(items) * 12 + 4

    entries = bytearray()
    extra = bytearray()
    offset = values_start
    for tag_id, value in items:
        raw = value.encode("ascii") + b"\x00"
        entries += struct.pack(">HHI", tag_id, 2, len(raw))  # type 2 = ASCII
        if len(raw) <= 4:
            entries += raw.ljust(4, b"\x00")
        else:
            entries += struct.pack(">I", offset)
            extra += raw
            offset += len(raw)

    tiff = (
        b"MM\x00\x2a"
        + struct.pack(">I", ifd_start)
        + struct.pack(">H", len(items))
        + bytes(entries)
        + struct.pack(">I", 0)
        + bytes(extra)
    )
    app1_payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + struct.pack(">H", len(app1_payload) + 2) + app1_payload
    return b"\xff\xd8" + app1 + b"\xff\xd9"


_TIFF_TAG_MAKE = 271
_TIFF_TAG_MODEL = 272
_TIFF_TAG_DATETIME = 306


def _scanned_pdf_bytes(lines: list[str]) -> bytes:
    """A real, valid PDF whose only page is a raster image of some text -
    genuinely has no text layer, same as a phone-scanned receipt saved as
    PDF, unlike _minimal_blank_pdf_bytes() which is blank."""
    src = pymupdf.open()
    page = src.new_page(width=400, height=600)
    y = 40
    for line in lines:
        page.insert_text((30, y), line, fontsize=14)
        y += 24
    image_bytes = page.get_pixmap(dpi=100).tobytes(output="jpg", jpg_quality=70)

    scanned = pymupdf.open()
    scanned_page = scanned.new_page(width=400, height=600)
    scanned_page.insert_image(scanned_page.rect, stream=image_bytes)
    return scanned.tobytes()


def _record(path: Path) -> FileRecord:
    return FileRecord(
        path=path,
        size_bytes=path.stat().st_size,
        modified_at=datetime.now(),
        extension=path.suffix.lower(),
    )


def test_extracts_text_from_a_real_pdf(tmp_path: Path):
    pdf_path = tmp_path / "invoice.pdf"
    pdf_path.write_bytes(_minimal_pdf_bytes("Invoice 12345 Acme Corp"))

    enriched = enrich(_record(pdf_path))

    assert enriched.content_snippet == "Invoice 12345 Acme Corp"


def test_only_reads_up_to_max_pages(tmp_path: Path):
    pdf_path = tmp_path / "long_report.pdf"
    pdf_path.write_bytes(
        _minimal_multi_page_pdf_bytes(["PAGE1", "PAGE2", "PAGE3", "PAGE4", "PAGE5"])
    )
    assert SNIPPET_MAX_PAGES == 3

    enriched = enrich(_record(pdf_path))

    assert "PAGE1" in enriched.content_snippet
    assert "PAGE3" in enriched.content_snippet
    assert "PAGE4" not in enriched.content_snippet
    assert "PAGE5" not in enriched.content_snippet


def test_scanned_pdf_with_no_text_layer_is_left_unenriched(tmp_path: Path):
    pdf_path = tmp_path / "scan.pdf"
    pdf_path.write_bytes(_minimal_blank_pdf_bytes())

    enriched = enrich(_record(pdf_path))

    assert enriched.content_snippet is None


def test_corrupted_pdf_falls_back_without_raising(tmp_path: Path):
    pdf_path = tmp_path / "broken.pdf"
    pdf_path.write_bytes(b"not actually a pdf")

    enriched = enrich(_record(pdf_path))

    assert enriched.content_snippet is None


def test_pdf_with_a_malformed_encrypt_reference_falls_back_without_raising(tmp_path: Path):
    # Regression test: this exact byte content was verified (before the fix)
    # to raise a bare AttributeError from *inside* PdfReader's own
    # constructor - a malformed /Encrypt trailer entry pointing at a
    # nonexistent object - which the original `except (PdfReadError,
    # OSError)` never caught. Without the fix, enrich() crashing here takes
    # down every other file in the same scanned batch too (a plain list
    # comprehension has no per-file isolation), not just this one.
    pdf_path = tmp_path / "malformed_encrypt.pdf"
    pdf_path.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n"
        b"4 0 obj\n<< /Length 5 >>\nstream\nGARBAGE\nendstream\nendobj\n"
        b"xref\n0 5\nGARBAGE_XREF_TABLE_THAT_IS_WRONG_LENGTH\n"
        b"trailer\n<< /Size 5 /Root 1 0 R /Encrypt 99 0 R >>\n"
        b"startxref\n9999999\n%%EOF"
    )

    other_path = tmp_path / "unrelated.txt"
    other_path.write_text("this file must still be scannable even if the pdf above blows up")

    enriched = [enrich(_record(p)) for p in (pdf_path, other_path)]  # must not raise

    assert enriched[0].content_snippet is None


def test_owner_password_pdf_is_decrypted_with_empty_user_password(tmp_path: Path):
    reader = PdfReader(BytesIO(_minimal_pdf_bytes("Contract between Acme and Beta")))
    writer = PdfWriter()
    writer.append(reader)
    writer.encrypt(user_password="", owner_password="ownersecret")

    pdf_path = tmp_path / "contract.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    enriched = enrich(_record(pdf_path))

    assert enriched.content_snippet == "Contract between Acme and Beta"


def test_non_pdf_extension_is_left_unenriched(tmp_path: Path):
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("some notes")

    enriched = enrich(_record(txt_path))

    assert enriched.content_snippet is None


def test_snippet_is_capped_at_max_chars(tmp_path: Path):
    long_text = "A" * (SNIPPET_MAX_CHARS + 500)
    pdf_path = tmp_path / "long.pdf"
    pdf_path.write_bytes(_minimal_pdf_bytes(long_text))

    enriched = enrich(_record(pdf_path))

    assert len(enriched.content_snippet) == SNIPPET_MAX_CHARS


# --- docx text extraction ---------------------------------------------------


def _minimal_docx_bytes(paragraphs: list[str]) -> bytes:
    document = Document()
    for text in paragraphs:
        document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_extracts_text_from_a_real_docx(tmp_path: Path):
    docx_path = tmp_path / "contract.docx"
    docx_path.write_bytes(_minimal_docx_bytes(["Agreement between Acme and Beta"]))

    enriched = enrich(_record(docx_path))

    assert enriched.content_snippet == "Agreement between Acme and Beta"


def test_docx_paragraphs_are_joined_with_newlines(tmp_path: Path):
    docx_path = tmp_path / "report.docx"
    docx_path.write_bytes(_minimal_docx_bytes(["First paragraph", "Second paragraph"]))

    enriched = enrich(_record(docx_path))

    assert enriched.content_snippet == "First paragraph\nSecond paragraph"


def test_empty_docx_is_left_unenriched(tmp_path: Path):
    docx_path = tmp_path / "blank.docx"
    docx_path.write_bytes(_minimal_docx_bytes([]))

    enriched = enrich(_record(docx_path))

    assert enriched.content_snippet is None


def test_corrupted_docx_falls_back_without_raising(tmp_path: Path):
    docx_path = tmp_path / "broken.docx"
    docx_path.write_bytes(b"not actually a docx")

    enriched = enrich(_record(docx_path))

    assert enriched.content_snippet is None


def test_docx_that_raises_while_reading_paragraphs_falls_back_without_raising(tmp_path: Path, monkeypatch):
    # Same class of gap proven directly on the PDF path: a .docx that
    # *opens* successfully (valid zip, valid package) can still raise
    # something python-docx doesn't document a narrow exception type for
    # once its content is actually touched (e.g. malformed XML in one
    # paragraph). Simulated here rather than hand-crafting malformed OOXML.
    docx_path = tmp_path / "explodes.docx"
    docx_path.write_bytes(_minimal_docx_bytes(["fine on the surface"]))

    class _ExplodingDocument:
        @property
        def paragraphs(self):
            raise RuntimeError("simulated malformed XML deep in a paragraph")

    monkeypatch.setattr(extractor_module, "Document", lambda path: _ExplodingDocument())

    enriched = enrich(_record(docx_path))  # must not raise

    assert enriched.content_snippet is None


def test_docx_snippet_is_capped_at_max_chars(tmp_path: Path):
    long_text = "A" * (SNIPPET_MAX_CHARS + 500)
    docx_path = tmp_path / "long.docx"
    docx_path.write_bytes(_minimal_docx_bytes([long_text]))

    enriched = enrich(_record(docx_path))

    assert len(enriched.content_snippet) == SNIPPET_MAX_CHARS


# --- pptx text extraction ---------------------------------------------------


def _minimal_pptx_bytes(slide_texts: list[list[str]]) -> bytes:
    """slide_texts: one list of text-box strings per slide."""
    presentation = Presentation()
    blank_layout = presentation.slide_layouts[6]  # blank layout, no placeholders
    for texts in slide_texts:
        slide = presentation.slides.add_slide(blank_layout)
        for text in texts:
            box = slide.shapes.add_textbox(0, 0, 1000000, 500000)
            box.text_frame.text = text
    buffer = BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def test_extracts_text_from_a_real_pptx(tmp_path: Path):
    pptx_path = tmp_path / "deck.pptx"
    pptx_path.write_bytes(_minimal_pptx_bytes([["Title Slide", "Subtitle text"]]))

    enriched = enrich(_record(pptx_path))

    assert enriched.content_snippet == "Title Slide\nSubtitle text"


def test_pptx_slides_are_joined_in_order(tmp_path: Path):
    pptx_path = tmp_path / "deck.pptx"
    pptx_path.write_bytes(_minimal_pptx_bytes([["Slide 1"], ["Slide 2"]]))

    enriched = enrich(_record(pptx_path))

    assert enriched.content_snippet == "Slide 1\nSlide 2"


def test_empty_pptx_is_left_unenriched(tmp_path: Path):
    pptx_path = tmp_path / "blank.pptx"
    pptx_path.write_bytes(_minimal_pptx_bytes([[]]))

    enriched = enrich(_record(pptx_path))

    assert enriched.content_snippet is None


def test_corrupted_pptx_falls_back_without_raising(tmp_path: Path):
    pptx_path = tmp_path / "broken.pptx"
    pptx_path.write_bytes(b"not actually a pptx")

    enriched = enrich(_record(pptx_path))

    assert enriched.content_snippet is None


def test_pptx_that_raises_while_reading_slides_falls_back_without_raising(tmp_path: Path, monkeypatch):
    # Same class of gap proven directly on the PDF path - see the docx
    # equivalent test above.
    pptx_path = tmp_path / "explodes.pptx"
    pptx_path.write_bytes(_minimal_pptx_bytes([["fine on the surface"]]))

    class _ExplodingPresentation:
        @property
        def slides(self):
            raise RuntimeError("simulated malformed content deeper in a slide")

    monkeypatch.setattr(extractor_module, "Presentation", lambda path: _ExplodingPresentation())

    enriched = enrich(_record(pptx_path))  # must not raise

    assert enriched.content_snippet is None


def test_pptx_snippet_is_capped_at_max_chars(tmp_path: Path):
    long_text = "A" * (SNIPPET_MAX_CHARS + 500)
    pptx_path = tmp_path / "long.pptx"
    pptx_path.write_bytes(_minimal_pptx_bytes([[long_text]]))

    enriched = enrich(_record(pptx_path))

    assert len(enriched.content_snippet) == SNIPPET_MAX_CHARS


# --- csv text extraction ------------------------------------------------------


def test_extracts_text_from_a_real_csv(tmp_path: Path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("name,amount\nAcme Corp,4471\n")

    enriched = enrich(_record(csv_path))

    assert enriched.content_snippet == "name,amount\nAcme Corp,4471"


def test_empty_csv_is_left_unenriched(tmp_path: Path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("")

    enriched = enrich(_record(csv_path))

    assert enriched.content_snippet is None


# --- xlsx text extraction -----------------------------------------------------


def _minimal_xlsx_bytes(rows: list[list]) -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    for row in rows:
        sheet.append(row)
    buffer = BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def test_extracts_text_from_a_real_xlsx(tmp_path: Path):
    xlsx_path = tmp_path / "data.xlsx"
    xlsx_path.write_bytes(_minimal_xlsx_bytes([["Name", "Amount"], ["Acme Corp", 4471]]))

    enriched = enrich(_record(xlsx_path))

    assert enriched.content_snippet == "Name, Amount\nAcme Corp, 4471"


def test_xlsx_rows_are_capped(tmp_path: Path):
    from siftr.core.extractor import _XLSX_SNIPPET_MAX_ROWS

    rows = [[f"row{i}"] for i in range(_XLSX_SNIPPET_MAX_ROWS + 20)]
    xlsx_path = tmp_path / "long.xlsx"
    xlsx_path.write_bytes(_minimal_xlsx_bytes(rows))

    enriched = enrich(_record(xlsx_path))

    assert f"row{_XLSX_SNIPPET_MAX_ROWS - 1}" in enriched.content_snippet
    assert f"row{_XLSX_SNIPPET_MAX_ROWS + 10}" not in enriched.content_snippet


def test_empty_xlsx_is_left_unenriched(tmp_path: Path):
    xlsx_path = tmp_path / "blank.xlsx"
    xlsx_path.write_bytes(_minimal_xlsx_bytes([]))

    enriched = enrich(_record(xlsx_path))

    assert enriched.content_snippet is None


def test_xlsx_that_raises_while_reading_rows_falls_back_without_raising(tmp_path: Path, monkeypatch):
    # Same class of gap proven directly on the PDF path - see the docx
    # equivalent test above. Also confirms workbook.close() still runs (the
    # original bare `finally` was correct about cleanup - the actual gap was
    # that it never stopped the exception from propagating).
    xlsx_path = tmp_path / "explodes.xlsx"
    xlsx_path.write_bytes(_minimal_xlsx_bytes([["fine", "on the surface"]]))
    closed = []

    class _ExplodingSheet:
        def iter_rows(self, **kwargs):
            raise RuntimeError("simulated malformed content in a row")

    class _ExplodingWorkbook:
        active = _ExplodingSheet()

        def close(self):
            closed.append(True)

    monkeypatch.setattr(extractor_module, "load_workbook", lambda *a, **k: _ExplodingWorkbook())

    enriched = enrich(_record(xlsx_path))  # must not raise

    assert enriched.content_snippet is None
    assert closed == [True]


def test_corrupted_xlsx_falls_back_without_raising(tmp_path: Path):
    xlsx_path = tmp_path / "broken.xlsx"
    xlsx_path.write_bytes(b"not actually an xlsx")

    enriched = enrich(_record(xlsx_path))

    assert enriched.content_snippet is None


def test_xlsx_snippet_is_capped_at_max_chars(tmp_path: Path):
    long_text = "A" * (SNIPPET_MAX_CHARS + 500)
    xlsx_path = tmp_path / "long_cell.xlsx"
    xlsx_path.write_bytes(_minimal_xlsx_bytes([[long_text]]))

    enriched = enrich(_record(xlsx_path))

    assert len(enriched.content_snippet) == SNIPPET_MAX_CHARS


# --- archive listing extraction ---------------------------------------------


def test_zip_snippet_lists_composition_and_sample_names(tmp_path: Path):
    zip_path = tmp_path / "photos.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("event/IMG_001.heic", "fake")
        zf.writestr("event/IMG_002.heic", "fake")
        zf.writestr("event/clip.mov", "fake")

    enriched = enrich(_record(zip_path))

    assert "3 files" in enriched.content_snippet
    assert "2 .heic" in enriched.content_snippet
    assert "1 .mov" in enriched.content_snippet
    assert "IMG_001.heic" in enriched.content_snippet


def test_zip_directory_entries_are_not_counted(tmp_path: Path):
    zip_path = tmp_path / "repo.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("src/", "")  # a directory entry, no content of its own
        zf.writestr("src/main.py", "print('hi')")

    enriched = enrich(_record(zip_path))

    assert "1 files" in enriched.content_snippet
    assert "1 .py" in enriched.content_snippet


def test_empty_zip_is_left_unenriched(tmp_path: Path):
    zip_path = tmp_path / "empty.zip"
    with zipfile.ZipFile(zip_path, "w"):
        pass

    enriched = enrich(_record(zip_path))

    assert enriched.content_snippet is None


def test_corrupted_zip_falls_back_without_raising(tmp_path: Path):
    zip_path = tmp_path / "broken.zip"
    zip_path.write_bytes(b"not actually a zip")

    enriched = enrich(_record(zip_path))

    assert enriched.content_snippet is None


def test_tar_gz_snippet_lists_composition(tmp_path: Path):
    tar_path = tmp_path / "backup.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, content in [("readme.txt", b"hi"), ("app.py", b"print(1)")]:
            data = BytesIO(content)
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tf.addfile(info, data)

    enriched = enrich(_record(tar_path))  # "backup.tar.gz" -> Path.suffix is ".gz"

    assert "2 files" in enriched.content_snippet
    assert "readme.txt" in enriched.content_snippet
    assert "app.py" in enriched.content_snippet


def test_corrupted_tgz_falls_back_without_raising(tmp_path: Path):
    tgz_path = tmp_path / "broken.tgz"
    tgz_path.write_bytes(b"not actually a tar")

    enriched = enrich(_record(tgz_path))

    assert enriched.content_snippet is None


def test_rar_extension_is_never_peeked(tmp_path: Path):
    # no dependency for reading .rar - must stay filename-only, same as
    # before this feature existed
    rar_path = tmp_path / "archive.rar"
    rar_path.write_bytes(b"anything")

    enriched = enrich(_record(rar_path))

    assert enriched.content_snippet is None


def test_zip_snippet_includes_exif_from_a_sample_photo(tmp_path: Path):
    zip_path = tmp_path / "photos.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "IMG_0001.jpg",
            _minimal_jpeg_with_exif_bytes(
                {_TIFF_TAG_MAKE: "Apple", _TIFF_TAG_MODEL: "iPhone 17", _TIFF_TAG_DATETIME: "2026:04:03 17:04:25"}
            ),
        )
        zf.writestr("IMG_0002.jpg", _minimal_jpeg_with_exif_bytes({}))

    enriched = enrich(_record(zip_path))

    assert "IMG_0001.jpg" in enriched.content_snippet
    assert "camera_make=Apple" in enriched.content_snippet
    assert "camera_model=iPhone 17" in enriched.content_snippet


def test_zip_snippet_has_no_exif_summary_when_no_sample_has_any(tmp_path: Path):
    zip_path = tmp_path / "photos.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("IMG_0001.jpg", _minimal_jpeg_with_exif_bytes({}))

    enriched = enrich(_record(zip_path))

    assert "Archive contains 1 files" in enriched.content_snippet
    assert "EXIF" not in enriched.content_snippet


def test_zip_exif_sampling_is_capped(tmp_path: Path):
    # only the first _ARCHIVE_EXIF_SAMPLE_SIZE (3) image entries get read -
    # not every photo in a large archive
    zip_path = tmp_path / "photos.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i in range(3):
            zf.writestr(f"blank_{i}.jpg", _minimal_jpeg_with_exif_bytes({}))
        zf.writestr(
            "real_one.jpg",
            _minimal_jpeg_with_exif_bytes({_TIFF_TAG_MAKE: "Canon", _TIFF_TAG_DATETIME: "2024:01:01 00:00:00"}),
        )

    enriched = enrich(_record(zip_path))

    # the 4th entry (the one with real EXIF) is never reached
    assert "camera_make=Canon" not in enriched.content_snippet


def test_zip_entry_larger_than_the_cap_is_never_read_into_memory(tmp_path: Path):
    # Regression test for a confirmed memory-exhaustion vector: a small
    # compressed file that decompresses to something enormous (a classic
    # zip-bomb technique) named like a photo must never be read fully into
    # memory just to sample its EXIF - skip it and move on to the next
    # candidate instead of trusting the entry's claimed name/extension.
    from siftr.core.extractor import _ARCHIVE_EXIF_MAX_ENTRY_BYTES

    zip_path = tmp_path / "photos.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # highly compressible - tiny on disk, huge once "read"
        zf.writestr("huge.jpg", b"\x00" * (_ARCHIVE_EXIF_MAX_ENTRY_BYTES + 1))
        zf.writestr(
            "real_one.jpg",
            _minimal_jpeg_with_exif_bytes({_TIFF_TAG_MAKE: "Canon", _TIFF_TAG_DATETIME: "2024:01:01 00:00:00"}),
        )

    enriched = enrich(_record(zip_path))  # must not blow up memory or raise

    assert "camera_make=Canon" in enriched.content_snippet  # the oversized entry was skipped, not the whole sample


def test_zip_with_no_image_extensions_never_attempts_exif_sampling(tmp_path: Path):
    zip_path = tmp_path / "code.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("main.py", "print('hi')")

    enriched = enrich(_record(zip_path))  # must not raise

    assert "EXIF" not in enriched.content_snippet


def test_tar_snippet_includes_exif_from_a_sample_photo(tmp_path: Path):
    import tarfile

    tar_path = tmp_path / "photos.tar"
    jpeg_bytes = _minimal_jpeg_with_exif_bytes(
        {_TIFF_TAG_MAKE: "Sony", _TIFF_TAG_MODEL: "A7", _TIFF_TAG_DATETIME: "2025:06:01 12:00:00"}
    )
    with tarfile.open(tar_path, "w") as tf:
        info = tarfile.TarInfo(name="IMG_0001.jpg")
        info.size = len(jpeg_bytes)
        tf.addfile(info, BytesIO(jpeg_bytes))

    enriched = enrich(_record(tar_path))

    assert "camera_make=Sony" in enriched.content_snippet


def test_tar_entry_larger_than_the_cap_is_never_read_into_memory(tmp_path: Path):
    import tarfile

    from siftr.core.extractor import _ARCHIVE_EXIF_MAX_ENTRY_BYTES

    tar_path = tmp_path / "photos.tar"
    huge = b"\x00" * (_ARCHIVE_EXIF_MAX_ENTRY_BYTES + 1)
    real = _minimal_jpeg_with_exif_bytes({_TIFF_TAG_MAKE: "Canon", _TIFF_TAG_DATETIME: "2024:01:01 00:00:00"})
    with tarfile.open(tar_path, "w") as tf:
        huge_info = tarfile.TarInfo(name="huge.jpg")
        huge_info.size = len(huge)
        tf.addfile(huge_info, BytesIO(huge))
        real_info = tarfile.TarInfo(name="real_one.jpg")
        real_info.size = len(real)
        tf.addfile(real_info, BytesIO(real))

    enriched = enrich(_record(tar_path))  # must not blow up memory or raise

    assert "camera_make=Canon" in enriched.content_snippet


# --- code snippet extraction ------------------------------------------------


def test_extracts_a_snippet_from_a_python_file(tmp_path: Path):
    py_path = tmp_path / "scraper.py"
    py_path.write_text("import requests\n\ndef fetch(url):\n    return requests.get(url)\n")

    enriched = enrich(_record(py_path))

    assert enriched.content_snippet == "import requests\n\ndef fetch(url):\n    return requests.get(url)"


def test_code_snippet_extraction_covers_common_languages(tmp_path: Path):
    for name in ("main.go", "app.js", "index.ts", "Main.java", "lib.rs"):
        path = tmp_path / name
        path.write_text(f"// {name}\ncontent")

        enriched = enrich(_record(path))

        assert enriched.content_snippet == f"// {name}\ncontent"


def test_code_snippet_is_capped_without_reading_the_whole_file(tmp_path: Path):
    py_path = tmp_path / "huge.py"
    py_path.write_text("A" * (SNIPPET_MAX_CHARS * 10))

    enriched = enrich(_record(py_path))

    assert len(enriched.content_snippet) == SNIPPET_MAX_CHARS


def test_non_utf8_code_file_degrades_instead_of_raising(tmp_path: Path):
    py_path = tmp_path / "legacy.py"
    py_path.write_bytes(b"# -*- coding: latin-1 -*-\nname = '\xe9'\n")  # invalid utf-8 byte

    enriched = enrich(_record(py_path))  # must not raise

    assert "coding: latin-1" in enriched.content_snippet
    assert "�" in enriched.content_snippet  # the invalid byte, replaced rather than crashing


# --- EXIF extraction ---------------------------------------------------------


def test_extracts_exif_from_a_real_jpeg(tmp_path: Path):
    jpeg_path = tmp_path / "photo.jpg"
    jpeg_path.write_bytes(
        _minimal_jpeg_with_exif_bytes(
            {
                _TIFF_TAG_MAKE: "Canon",
                _TIFF_TAG_MODEL: "Canon EOS 90D",
                _TIFF_TAG_DATETIME: "2024:05:01 10:30:00",
            }
        )
    )

    enriched = enrich(_record(jpeg_path))

    assert enriched.exif == {
        "camera_make": "Canon",
        "camera_model": "Canon EOS 90D",
        "date_taken": "2024:05:01 10:30:00",
    }


def test_jpeg_with_no_exif_is_left_unenriched(tmp_path: Path):
    jpeg_path = tmp_path / "no_exif.jpg"
    jpeg_path.write_bytes(_minimal_jpeg_with_exif_bytes({}))

    enriched = enrich(_record(jpeg_path))

    assert enriched.exif is None


def test_file_with_jpg_extension_that_isnt_actually_a_jpeg_falls_back_without_raising(tmp_path: Path):
    jpeg_path = tmp_path / "renamed.jpg"
    jpeg_path.write_bytes(b"not actually a jpeg")

    enriched = enrich(_record(jpeg_path))  # must not raise

    assert enriched.exif is None


def test_png_extension_gets_no_exif_extraction(tmp_path: Path):
    # exifread only understands JPEG/TIFF-family markers - PNG uses a
    # different metadata mechanism entirely, so this is deliberately unsupported.
    png_path = tmp_path / "image.png"
    png_path.write_bytes(_minimal_jpeg_with_exif_bytes({_TIFF_TAG_MAKE: "Canon"}))  # content irrelevant

    enriched = enrich(_record(png_path))

    assert enriched.exif is None


# --- scanned (text-less) PDF -> rendered page_image --------------------------


def test_scanned_pdf_gets_its_first_page_rendered_as_an_image(tmp_path: Path):
    pdf_path = tmp_path / "receipt.pdf"
    pdf_path.write_bytes(_scanned_pdf_bytes(["ACME GROCERY", "TOTAL: $11.24"]))

    enriched = enrich(_record(pdf_path))

    assert enriched.content_snippet is None  # confirms this really has no text layer
    assert enriched.page_image is not None
    assert enriched.page_image.startswith(b"\xff\xd8")  # a JPEG


def test_pdf_with_real_text_does_not_get_rendered(tmp_path: Path):
    # The rendering step is only worth the cost when there's genuinely
    # nothing else to go on - a text-bearing PDF already has a cheaper,
    # better signal in content_snippet.
    pdf_path = tmp_path / "invoice.pdf"
    pdf_path.write_bytes(_minimal_pdf_bytes("Invoice 12345"))

    enriched = enrich(_record(pdf_path))

    assert enriched.content_snippet == "Invoice 12345"
    assert enriched.page_image is None


def test_corrupted_pdf_gets_no_page_image_either(tmp_path: Path):
    pdf_path = tmp_path / "broken.pdf"
    pdf_path.write_bytes(b"not actually a pdf")

    enriched = enrich(_record(pdf_path))  # must not raise

    assert enriched.content_snippet is None
    assert enriched.page_image is None


def test_non_pdf_extension_never_gets_a_page_image(tmp_path: Path):
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("some notes")

    enriched = enrich(_record(txt_path))

    assert enriched.page_image is None


# --- enrich() never raises ---------------------------------------------------
#
# Callers run enrich over a whole scan in a bare list comprehension, so
# anything escaping one file costs every other file in the folder. These
# are the escapes that actually happened, plus the backstop.


def _encrypted_zip(path: Path) -> None:
    """A zip whose entries are flagged encrypted - what any password-
    protected archive in a Downloads folder looks like. The listing stays
    readable; only reading an entry's bytes fails, and it fails with
    RuntimeError rather than anything in the OSError family."""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("IMG_1.jpg", b"\xff\xd8\xff" * 200)
    raw = bytearray(path.read_bytes())
    for i in range(len(raw) - 3):
        if raw[i : i + 4] == b"PK\x03\x04":
            raw[i + 6] |= 0x01
        elif raw[i : i + 4] == b"PK\x01\x02":
            raw[i + 8] |= 0x01
    path.write_bytes(bytes(raw))


def test_a_password_protected_zip_does_not_raise(tmp_path: Path):
    archive = tmp_path / "photos.zip"
    _encrypted_zip(archive)

    enrich(_record(archive))  # must not raise


def test_a_password_protected_zip_still_yields_its_listing(tmp_path: Path):
    # The EXIF sample is the part that can't be read - the entry names
    # still classify the archive, so this degrades rather than going blank.
    archive = tmp_path / "photos.zip"
    _encrypted_zip(archive)

    enriched = enrich(_record(archive))

    assert enriched.content_snippet is not None
    assert "IMG_1.jpg" in enriched.content_snippet


@pytest.mark.parametrize("extension", ["docx", "pptx", "xlsx"])
def test_a_valid_zip_that_is_not_a_valid_office_package_does_not_raise(tmp_path: Path, extension):
    # A half-finished download, or something else renamed .docx: a real zip
    # whose XML is malformed. The library's own PackageNotFoundError never
    # fires - lxml raises XMLSyntaxError from inside the constructor.
    path = tmp_path / f"report.{extension}"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", "<garbage")

    enriched = enrich(_record(path))

    assert enriched.content_snippet is None  # filename-only classification


def test_an_extractor_that_raises_anything_leaves_the_record_unenriched(tmp_path: Path, monkeypatch):
    # The backstop. Individual extractors catch what they can name; this is
    # what keeps the next unnameable parser failure from costing a whole run.
    path = tmp_path / "notes.py"
    path.write_text("print('hello')")

    def _boom(_path):
        raise ValueError("some parser's undocumented failure mode")

    monkeypatch.setitem(extractor_module._SNIPPET_EXTRACTORS, ".py", _boom)

    enriched = enrich(_record(path))

    assert enriched.content_snippet is None
    assert enriched.path == path  # the record itself survives intact


def test_one_unreadable_file_does_not_stop_the_others_in_the_same_scan(tmp_path: Path):
    # The shape that matters: enrich() is called across a whole folder, and
    # a single bad file used to take every good one down with it.
    _encrypted_zip(tmp_path / "photos.zip")
    with zipfile.ZipFile(tmp_path / "report.docx", "w") as zf:
        zf.writestr("[Content_Types].xml", "<garbage")
    good = tmp_path / "script.py"
    good.write_text("import os\n")

    enriched = [enrich(_record(p)) for p in sorted(tmp_path.iterdir())]

    by_name = {r.path.name: r for r in enriched}
    assert by_name["script.py"].content_snippet == "import os"
    assert by_name["photos.zip"].content_snippet is not None
    assert by_name["report.docx"].content_snippet is None
