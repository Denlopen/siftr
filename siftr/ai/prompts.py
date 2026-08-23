"""Prompt templates for the Ollama-backed classifier."""

from __future__ import annotations

import hashlib

from siftr.models import FileRecord

CLASSIFY_TEMPLATE = """\
You organize files into an existing folder taxonomy. Pick exactly one \
category from the taxonomy below and copy it into your response \
character-for-character, including any "/" it contains - never split it, \
abbreviate it, or invent a new one. {response_shape}

Taxonomy:
{taxonomy}

File:
name: {filename}
extension: {extension}
size_bytes: {size_bytes}
content_snippet: {content_snippet}
exif: {exif}
"""


CLASSIFY_IMAGE_TEMPLATE = """\
You organize files into an existing folder taxonomy. An image showing this \
file's actual content is attached - it might be a rendered page from a \
scanned document, or the file's own real pixels (e.g. a photo, screenshot, \
or graphic). Look at it to see what it actually is before deciding. If the \
image contains visible text, equations, labels, or other identifying \
details, read them carefully and describe the specific subject matter - \
not just the general type of content. For example, say what topic the \
writing or equations are actually about, not just that it's "a math page" \
or "a document." Pick exactly one category from the taxonomy below and \
copy it into your response character-for-character, including any "/" it \
contains - never split it, abbreviate it, or invent a new one. \
{response_shape}

Taxonomy:
{taxonomy}

File:
name: {filename}
extension: {extension}
size_bytes: {size_bytes}
"""


_BASE_RESPONSE_SHAPE = """\
Respond with JSON only: {{"category": str, "confidence": float between 0 \
and 1, "reason": str}}.

Example: if the taxonomy contains "Documents/Invoices: receipts, invoices, \
bills" and the file is an invoice, respond with {{"category": \
"Documents/Invoices", "confidence": 0.9, "reason": "filename and content \
match an invoice"}} - never {{"category": "Documents", ...}}.\
"""

# Kept as its own response-shape variant (rather than an addendum bolted
# onto the base one) so the JSON schema declaration and the worked example
# always agree with each other, and so a file where renaming isn't
# requested never even mentions the field - a model asked for a field it
# doesn't need is a model with one more way to get the response malformed.
_RENAME_RESPONSE_SHAPE = """\
Also propose a better filename for this file based on its actual content, \
not the existing name - a short, descriptive, filesystem-safe name with no \
extension and no "/" or path separators (the extension and destination \
folder are handled separately; you only choose the descriptive part). If \
the document has its own overall title or heading - typically near the \
top, describing what the whole file is about - prefer that over a \
narrower code or label that only refers to one section or sub-task within \
it (e.g. a project name mentioned partway through one exercise of a \
multi-part document is not a good stand-in for the document's actual \
title). Only once you've considered the overall title: if the content \
reveals a natural identifying prefix - a course or project code, an \
invoice number, a document type like "Report" or "Notes" - lead the name \
with it, the way a person filing folders by hand would. Only use terms, \
numbers, or labels that literally appear in the content below - never \
invent a stage number, question number, project phase, or other \
structural detail the content doesn't actually state, even if it sounds \
plausible. Never reuse the file's current name, or any part of it - \
especially a hash, ID, or random-looking string - inside your suggestion; \
if you can't describe the content well enough to avoid that, use null \
instead of just decorating the old name with a generic label. If the \
existing name is already clear, or you aren't confident about a better \
one, also use null rather than guessing. Respond with JSON only: \
{{"category": str, "confidence": float between 0 and 1, "reason": str, \
"suggested_filename": str or null}}.

Example: if the taxonomy contains "Documents/Invoices: receipts, invoices, \
bills" and the file (named e.g. "a83f9c2.pdf") is an invoice from Acme Corp \
numbered 4471, respond with {{"category": "Documents/Invoices", \
"confidence": 0.9, "reason": "filename and content match an invoice", \
"suggested_filename": "Acme Corp Invoice 4471"}} - note "a83f9c2" is gone \
entirely, not folded into the new name - and never {{"category": \
"Documents", ...}}.\
"""

# Image-only variants of the two shapes above, each adding a
# "contains_handwriting" field. Never mixed into the shared text-path
# shapes - asking a text prompt (real extracted text, no image attached) to
# judge handwriting is meaningless and just gives the model one more way to
# produce a nonsense answer.
_IMAGE_BASE_RESPONSE_SHAPE = """\
Also indicate whether the image shows actual handwritten text - cursive or \
hand-printed by a person - as opposed to printed/typed text or no text at \
all. Set "contains_handwriting" to true only when you can see genuine \
handwriting; still classify the file as usual even when it's true - a \
handwritten note is still something you can categorize. Respond with JSON \
only: {{"category": str, "confidence": float between 0 and 1, "reason": \
str, "contains_handwriting": bool}}.

Example: if the taxonomy contains "Documents/Invoices: receipts, invoices, \
bills" and the image shows a printed receipt, respond with {{"category": \
"Documents/Invoices", "confidence": 0.9, "reason": "the image shows a \
printed receipt", "contains_handwriting": false}} - never {{"category": \
"Documents", ...}}.\
"""

_IMAGE_RENAME_RESPONSE_SHAPE = """\
Also propose a better filename for this file based on its actual content, \
not the existing name - a short, descriptive, filesystem-safe name with no \
extension and no "/" or path separators (the extension and destination \
folder are handled separately; you only choose the descriptive part). If \
the image shows the document's own overall title or heading - typically \
near the top, describing what the whole page is about - prefer that over \
a narrower code or label that only refers to one section or sub-task \
within it. Only once you've considered the overall title: if the content \
reveals a natural identifying prefix - a course or project code, an \
invoice number, a document type like "Report" or "Notes" - lead the name \
with it, the way a person filing folders by hand would. Only use terms, \
numbers, or labels that literally appear in the content - never invent a \
stage number, question number, project phase, or other structural detail \
the content doesn't actually state, even if it sounds plausible. Never \
reuse the file's current name, or any part of it - especially a hash, ID, \
or random-looking string - inside your suggestion; if you can't describe \
the content well enough to avoid that, use null instead of just \
decorating the old name with a generic label. If the existing name is \
already clear, or you aren't confident about a better one, also use null \
rather than guessing. Also indicate whether the image shows actual \
handwritten text - cursive or hand-printed by a person - as opposed to \
printed/typed text or no text at all. Set "contains_handwriting" to true \
only when you can see genuine handwriting. Respond with JSON only: \
{{"category": str, "confidence": float between 0 and 1, "reason": str, \
"suggested_filename": str or null, "contains_handwriting": bool}}.

Example: if the taxonomy contains "Documents/Invoices: receipts, invoices, \
bills" and the image (named e.g. "a83f9c2.pdf") shows a printed invoice \
from Acme Corp numbered 4471, respond with {{"category": \
"Documents/Invoices", "confidence": 0.9, "reason": "the image shows a \
printed invoice", "suggested_filename": "Acme Corp Invoice 4471", \
"contains_handwriting": false}} - note "a83f9c2" is gone entirely, not \
folded into the new name - and never {{"category": "Documents", ...}}.\
"""


_DISAMBIGUATION_TEMPLATE = """\
Two files were about to get the same destination filename. Propose two \
different, more specific names so their difference is clear - e.g. a draft \
vs a final version, one stage vs a full report, different sections of the \
same project - instead of a generic numeric suffix. Base each name only on \
that file's own content below, not the other's. If a file's content \
reveals a natural identifying prefix - a course or project code, an \
invoice number, a document type - lead with it. Only use terms, numbers, \
or labels that literally appear in that file's own content below - never \
invent a stage number, question number, project phase, or other \
structural detail the content doesn't actually state, even if it sounds \
plausible. Each name should be short, descriptive, filesystem-safe, with \
no extension and no "/" or path separators. Never reuse either file's \
current name, or any part of it (especially a hash, ID, or random-looking \
string), inside your suggestion. If you genuinely can't tell the two \
apart, or aren't confident about a better name for one of them, use null \
for that one - a fallback numeric suffix is a better outcome than a wrong \
guess.

Respond with JSON only: {{"filename_a": str or null, "filename_b": str or \
null, "reason": str}}.

File A:
name: {filename_a}
content_snippet: {content_snippet_a}

File B:
name: {filename_b}
content_snippet: {content_snippet_b}
"""

# Folded into storage/cache.py's classification cache key so any edit to a
# template above - a reworded instruction, a new rule - naturally
# invalidates every previously-cached result derived from the old wording,
# instead of silently serving stale answers forever. Deliberately derived
# from the actual template text (not a manually-bumped counter) - a version
# number is too easy to forget to bump on exactly the kind of small wording
# tweak this project keeps making.
PROMPT_VERSION = hashlib.sha256(
    "".join(
        [
            CLASSIFY_TEMPLATE,
            CLASSIFY_IMAGE_TEMPLATE,
            _BASE_RESPONSE_SHAPE,
            _RENAME_RESPONSE_SHAPE,
            _IMAGE_BASE_RESPONSE_SHAPE,
            _IMAGE_RENAME_RESPONSE_SHAPE,
            _DISAMBIGUATION_TEMPLATE,
        ]
    ).encode("utf-8")
).hexdigest()[:12]


def render_disambiguation(record_a: FileRecord, record_b: FileRecord) -> str:
    return _DISAMBIGUATION_TEMPLATE.format(
        filename_a=record_a.path.name,
        content_snippet_a=record_a.content_snippet or "(none)",
        filename_b=record_b.path.name,
        content_snippet_b=record_b.content_snippet or "(none)",
    )


def render(taxonomy: dict[str, str], record: FileRecord, suggest_filename: bool = False) -> str:
    exif_line = ", ".join(f"{key}={value}" for key, value in record.exif.items()) if record.exif else "(none)"
    return CLASSIFY_TEMPLATE.format(
        response_shape=_RENAME_RESPONSE_SHAPE if suggest_filename else _BASE_RESPONSE_SHAPE,
        taxonomy=_render_taxonomy(taxonomy),
        filename=record.path.name,
        extension=record.extension,
        size_bytes=record.size_bytes,
        content_snippet=record.content_snippet or "(none)",
        exif=exif_line,
    )


def render_image(
    taxonomy: dict[str, str],
    record: FileRecord,
    suggest_filename: bool = False,
    ask_handwriting: bool = False,
) -> str:
    if ask_handwriting:
        response_shape = _IMAGE_RENAME_RESPONSE_SHAPE if suggest_filename else _IMAGE_BASE_RESPONSE_SHAPE
    else:
        response_shape = _RENAME_RESPONSE_SHAPE if suggest_filename else _BASE_RESPONSE_SHAPE
    return CLASSIFY_IMAGE_TEMPLATE.format(
        response_shape=response_shape,
        taxonomy=_render_taxonomy(taxonomy),
        filename=record.path.name,
        extension=record.extension,
        size_bytes=record.size_bytes,
    )


def _render_taxonomy(taxonomy: dict[str, str]) -> str:
    return "\n".join(f"- {folder}: {hint}" for folder, hint in taxonomy.items())
