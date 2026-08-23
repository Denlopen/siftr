from datetime import datetime
from pathlib import Path

from siftr.ai.prompts import render, render_image
from siftr.models import FileRecord

TAXONOMY = {
    "Documents/Invoices": "receipts, invoices, bills",
    "Images/Photos": "photos, camera images",
}


def _record(**overrides) -> FileRecord:
    defaults = dict(
        path=Path("/watched/statement.pdf"),
        size_bytes=1234,
        modified_at=datetime.now(),
        extension=".pdf",
    )
    return FileRecord(**{**defaults, **overrides})


def test_taxonomy_is_rendered_as_one_line_per_category():
    prompt = render(TAXONOMY, _record())

    assert "- Documents/Invoices: receipts, invoices, bills" in prompt
    assert "- Images/Photos: photos, camera images" in prompt


def test_file_fields_are_rendered():
    prompt = render(TAXONOMY, _record(size_bytes=999))

    assert "name: statement.pdf" in prompt
    assert "extension: .pdf" in prompt
    assert "size_bytes: 999" in prompt


def test_missing_content_snippet_and_exif_render_as_none():
    prompt = render(TAXONOMY, _record(content_snippet=None, exif=None))

    assert "content_snippet: (none)" in prompt
    assert "exif: (none)" in prompt


def test_content_snippet_is_included_verbatim():
    prompt = render(TAXONOMY, _record(content_snippet="Invoice #123, total due $50"))

    assert "content_snippet: Invoice #123, total due $50" in prompt


def test_exif_tags_are_rendered_as_key_value_pairs():
    prompt = render(
        TAXONOMY,
        _record(exif={"camera_make": "Canon", "camera_model": "Canon EOS 90D"}),
    )

    assert "exif: camera_make=Canon, camera_model=Canon EOS 90D" in prompt


# --- render_image (vision-model prompt for a scanned/text-less PDF) -------


def test_image_prompt_includes_taxonomy_and_file_fields():
    prompt = render_image(TAXONOMY, _record(path=Path("/watched/receipt.pdf"), extension=".pdf"))

    assert "- Documents/Invoices: receipts, invoices, bills" in prompt
    assert "name: receipt.pdf" in prompt
    assert "extension: .pdf" in prompt


def test_image_prompt_never_mentions_content_snippet_or_exif():
    # There is none - the image itself is the signal, sent separately as
    # message.images, not interpolated into the text prompt.
    prompt = render_image(TAXONOMY, _record())

    assert "content_snippet" not in prompt
    assert "exif:" not in prompt


# --- suggest_filename ------------------------------------------------------


def test_filename_suggestion_not_requested_by_default():
    prompt = render(TAXONOMY, _record())

    assert "suggested_filename" not in prompt


def test_filename_suggestion_requested_when_enabled():
    prompt = render(TAXONOMY, _record(), suggest_filename=True)

    assert "suggested_filename" in prompt


def test_image_prompt_filename_suggestion_not_requested_by_default():
    prompt = render_image(TAXONOMY, _record())

    assert "suggested_filename" not in prompt


def test_image_prompt_filename_suggestion_requested_when_enabled():
    prompt = render_image(TAXONOMY, _record(), suggest_filename=True)

    assert "suggested_filename" in prompt


def test_image_prompt_asks_for_specific_subject_matter_not_just_general_type():
    prompt = render_image(TAXONOMY, _record())

    assert "specific subject matter" in prompt


def test_rename_prompt_forbids_inventing_structural_details():
    prompt = render(TAXONOMY, _record(), suggest_filename=True)

    assert "never invent a stage number" in prompt


def test_image_rename_prompt_forbids_inventing_structural_details():
    prompt = render_image(TAXONOMY, _record(), suggest_filename=True)

    assert "never invent a stage number" in prompt


def test_rename_prompt_prefers_the_documents_own_title_over_a_narrower_label():
    prompt = render(TAXONOMY, _record(), suggest_filename=True)

    assert "prefer that over a narrower code or label" in prompt


def test_image_rename_prompt_prefers_the_documents_own_title_over_a_narrower_label():
    prompt = render_image(TAXONOMY, _record(), suggest_filename=True)

    assert "prefer that over a narrower code or label" in prompt


# --- ask_handwriting (vision-only) -----------------------------------------


def test_handwriting_not_requested_by_default():
    prompt = render_image(TAXONOMY, _record())

    assert "contains_handwriting" not in prompt


def test_handwriting_requested_when_enabled():
    prompt = render_image(TAXONOMY, _record(), ask_handwriting=True)

    assert "contains_handwriting" in prompt


def test_handwriting_and_rename_can_both_be_requested_together():
    prompt = render_image(TAXONOMY, _record(), suggest_filename=True, ask_handwriting=True)

    assert "contains_handwriting" in prompt
    assert "suggested_filename" in prompt


def test_render_never_offers_ask_handwriting():
    # the text-path prompt has no ask_handwriting parameter at all - asking
    # a text extraction to judge handwriting is meaningless, no image is
    # ever attached to that call
    import inspect

    from siftr.ai.prompts import render as render_text

    assert "ask_handwriting" not in inspect.signature(render_text).parameters


# --- render_disambiguation (only called by planner.py on a real collision) --


def test_disambiguation_prompt_includes_both_files_content():
    from siftr.ai.prompts import render_disambiguation

    prompt = render_disambiguation(
        _record(path=Path("/watched/a.pdf"), content_snippet="Content of file A"),
        _record(path=Path("/watched/b.pdf"), content_snippet="Content of file B"),
    )

    assert "a.pdf" in prompt
    assert "Content of file A" in prompt
    assert "b.pdf" in prompt
    assert "Content of file B" in prompt


def test_disambiguation_prompt_forbids_inventing_structural_details():
    from siftr.ai.prompts import render_disambiguation

    prompt = render_disambiguation(_record(), _record(path=Path("/watched/other.pdf")))

    assert "never invent a stage number" in prompt
