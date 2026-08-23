"""Suggest a category + destination for a FileRecord.

Two interchangeable backends, both returning the same shape, so `planner.py`
never needs to know which one produced a suggestion.
"""

from __future__ import annotations

import fnmatch
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from numbers import Real
from pathlib import Path

from siftr.ai import ollama_client, prompts
from siftr.ai.ollama_client import DEFAULT_TIMEOUT_SECONDS, OllamaError
from siftr.models import FileRecord

# Extensions the rule-based classifier will commit to with full confidence,
# because the extension alone genuinely determines the answer. Deliberately
# excludes ambiguous types like .pdf/.docx (could be an invoice, a contract,
# a book) - guessing wrong at confidence 1.0 is worse than not guessing.
# Disambiguating those is exactly what the content-reading OllamaClassifier
# is for.
_EXTENSION_CATEGORY: dict[str, str] = {
    ".zip": "Code/Archives",
    ".tar": "Code/Archives",
    ".gz": "Code/Archives",
    ".tgz": "Code/Archives",
    ".rar": "Code/Archives",
    ".7z": "Code/Archives",
    ".dmg": "Installers",
    ".exe": "Installers",
    ".msi": "Installers",
    ".pkg": "Installers",
    ".appimage": "Installers",
    ".jpg": "Images/Photos",
    ".jpeg": "Images/Photos",
    ".png": "Images/Photos",
    ".heic": "Images/Photos",
    ".gif": "Images/Photos",
}

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".gif"}
_SCREENSHOT_MARKERS = ("screenshot", "screen shot", "screen recording")

# Archive extensions extractor.py can actually peek inside (via stdlib
# zipfile/tarfile) to get a real content_snippet - .rar and .7z are also in
# _EXTENSION_CATEGORY above but never get peeked (no dependency for reading
# them), so they're deliberately left out here and keep the plain rule.
_PEEKABLE_ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz", ".tgz"}

# Extensions where the filename is often functionally load-bearing, not
# just descriptive: a Java public class name must match its filename, a
# script or notebook may be referenced by name from elsewhere. Renaming
# these automatically risks silently breaking something a plain move never
# would, so they're never candidates for a suggested rename, regardless of
# config - deliberately a separate list from extractor.py's code-snippet
# extensions, since "worth reading as text" and "unsafe to rename" are
# different questions that happen to mostly overlap.
_RENAME_EXCLUDED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".kt",
    ".c", ".h", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift", ".sh",
    ".ipynb",
}

_MAX_SUGGESTED_FILENAME_LENGTH = 100
_MIN_STEM_LENGTH_TO_CHECK_REUSE = 8

# The vision model's own stated confidence doesn't track whether it's
# actually right - observed directly: the same non-photographic image (a
# generic vector illustration) got four different, fully-confident (90-
# 100%), fully wrong category guesses across four separate runs, each with
# specific invented detail (a QR code and course code in one run, a GitHub
# repo and code editor in another) that simply isn't in the image. A vision
# guess is discounted before it's ever compared to confidence_threshold, so
# it needs real margin to clear the same bar a text guess (reading real
# extracted content, not pixels) does. Deliberately not applied to the
# handwriting-review routing confidence (see _flag_for_handwriting_review) -
# that confidence is a claim about the routing decision itself, not about
# the (already-distrusted) category guess.
_VISION_CONFIDENCE_DISCOUNT = 0.55

# Fixed, code-controlled destination for a file the vision model flagged as
# containing handwriting - never taken from the model's own "category"
# field, so (like "Unsorted") it doesn't need to appear in the user's
# configured taxonomy at all.
HANDWRITING_REVIEW_CATEGORY = "Needs Review/Handwriting"


def wants_filename_suggestion(record: FileRecord, suggest_filenames: bool) -> bool:
    return suggest_filenames and record.extension.lower() not in _RENAME_EXCLUDED_EXTENSIONS


def wants_vision_classification(record: FileRecord, vision_model: str | None) -> bool:
    """Best-effort prediction of whether OllamaClassifier.classify() will
    route this record to the vision model - used by the cache to build a
    key without duplicating classify()'s actual file-readability check (a
    record whose image file becomes unreadable between scan and classify
    still falls back to text there; this is a good-enough approximation for
    a cache key, not a guarantee of what will actually happen)."""
    if not vision_model:
        return False
    if not record.content_snippet and record.page_image:
        return True
    return record.extension.lower() in _IMAGE_EXTENSIONS


def wants_content_aware_classification(record: FileRecord) -> bool:
    """True when extractor.py peeked inside an archive and found a real
    listing to read - RuleBasedClassifier would otherwise confidently rule-
    match .zip/.tar/.gz/.tgz straight to Code/Archives regardless of what's
    actually inside (a photo dump zipped up is not source code). Used the
    same way wants_vision_classification is: to defer to a content-aware
    classifier instead of letting a confident-but-blind extension rule win."""
    return record.extension.lower() in _PEEKABLE_ARCHIVE_EXTENSIONS and bool(record.content_snippet)


@dataclass
class Suggestion:
    category: str
    destination_subpath: str
    confidence: float
    reason: str
    suggested_filename: str | None = None
    # True only for a genuine technical failure (Ollama unreachable, timed
    # out, or returned something unparseable) - distinct from confidence 0.0
    # meaning "the model looked and nothing fit confidently enough", which
    # planner.py should never report as an error. See _unsorted_failure().
    failed: bool = False


class ClassifierUnavailable(Exception):
    """Raised by Classifier.check_ready() when the backend can't currently
    classify anything at all (e.g. Ollama unreachable, or the model isn't
    pulled). Meant to be checked once, up front, so a whole run doesn't have
    to fail file-by-file (each one silently becoming a dropped, below-
    threshold suggestion) before the user notices something is wrong.
    """


class Classifier(ABC):
    @abstractmethod
    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        """Never raises for an unrecognized file - return a confidence-0.0
        Suggestion instead, and let planner.py decide whether to surface it."""

    def check_ready(self) -> None:
        """Raise ClassifierUnavailable if this backend can't currently
        classify anything. Default: always ready - only a backend with an
        external dependency (Ollama) needs to override this."""

    def disambiguate_filenames(
        self, record_a: FileRecord, record_b: FileRecord
    ) -> tuple[str | None, str | None]:
        """Called by planner.py only when two proposals in the same batch
        collided on the same destination filename - a chance to name them so
        their difference is clear (a draft vs a final version, one stage vs
        a full report) instead of falling back to a meaningless numeric
        suffix. Default: no opinion. Only a backend that can read real
        content again (OllamaClassifier, and only when suggest_filenames_text
        is on) overrides this; every other classifier leaves planner.py's
        existing "(1)" suffix fallback untouched."""
        return None, None


class RuleBasedClassifier(Classifier):
    """Stage 1: pure extension -> taxonomy-key matching. No AI, no network."""

    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        category = self._match_category(record)

        if category is None:
            return Suggestion(
                category="Unsorted",
                destination_subpath="",
                confidence=0.0,
                reason=f"no rule for extension {record.extension!r}",
            )

        if category not in taxonomy:
            return Suggestion(
                category="Unsorted",
                destination_subpath="",
                confidence=0.0,
                reason=f"rule suggested {category!r}, but it isn't in your configured taxonomy",
            )

        return Suggestion(
            category=category,
            destination_subpath=f"{category}/{record.path.name}",
            confidence=1.0,
            reason=f"extension {record.extension!r} always maps to {category!r}",
        )

    def _match_category(self, record: FileRecord) -> str | None:
        extension = record.extension.lower()

        if extension in _IMAGE_EXTENSIONS and self._looks_like_screenshot(record.path.name):
            return "Images/Screenshots"

        return _EXTENSION_CATEGORY.get(extension)

    @staticmethod
    def _looks_like_screenshot(filename: str) -> bool:
        lowered = filename.lower()
        return any(marker in lowered for marker in _SCREENSHOT_MARKERS)


class CustomRuleClassifier(Classifier):
    """Stage 0, ahead of even RuleBasedClassifier: user-defined filename-glob
    rules (config's custom_rules), so a pattern you already know cold (e.g.
    "*.ics" -> Calendar) never has to wait for or pay for an LLM call.

    Uses the exact same fnmatch glob syntax as config's ignore_patterns, so
    there's only one pattern language in this whole tool to learn. Matches
    on the filename only, never content - the entire point is a free,
    extraction-free decision, the same reason RuleBasedClassifier's
    extension rules never look past the extension either.

    Rules are checked in the order they're configured; the first match
    wins. A pattern matching a category that isn't (or isn't yet) in your
    taxonomy is reported the same way RuleBasedClassifier reports an
    unrecognized extension - Unsorted with a clear reason - rather than
    being rejected at config-load time, so you can define a rule before
    adding its category to the taxonomy without an error.
    """

    def __init__(self, rules: list[tuple[str, str]]):
        self.rules = rules

    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        name = record.path.name
        for pattern, category in self.rules:
            if not fnmatch.fnmatch(name, pattern):
                continue
            if category not in taxonomy:
                return _unsorted(
                    f"custom rule {pattern!r} suggested {category!r}, but it isn't in your configured taxonomy"
                )
            return Suggestion(
                category=category,
                destination_subpath=f"{category}/{name}",
                confidence=1.0,
                reason=f"filename matches your custom rule {pattern!r}",
            )
        return _unsorted("no custom rule matched")


class OllamaClassifier(Classifier):
    """Stage 2: local LLM reasons over filename + snippet + taxonomy.

    Trusts the model for exactly two things: which taxonomy category fits,
    and how confident it is. destination_subpath is never taken from the
    model's own output - it's rebuilt here from the (taxonomy-validated)
    category plus the file's real name, the same way RuleBasedClassifier
    builds it. That keeps a hallucinating or prompt-injected model from ever
    controlling an output path string, on top of planner.py's own
    independent boundary check.

    When a file has no content_snippet but does have a rendered page_image
    (a scanned/text-less PDF - see extractor.py) and a vision_model is
    configured, that image is sent to the vision model instead of a text
    prompt. Without vision_model set, those files just fall back to the
    plain text path with no snippet, same as before this existed.

    An actual image file (.jpg/.png/etc.) goes straight to the vision model
    too, whenever one is configured - never the text path. Confidence-gating
    this (only escalate to vision when the text guess looks unsure) sounds
    appealing but doesn't actually work: a model can be confidently wrong
    from a filename alone (e.g. a webpage logo named like a photo), not just
    honestly unsure, so a confidence check never catches that case. Looking
    at the real pixels is the only thing that does. Without vision_model
    set, or if the file can't be read from disk, it falls back to the plain
    text path.

    suggest_filenames_text and suggest_filenames_vision independently gate
    filename suggestions on the text and vision paths - eligible files (see
    _RENAME_EXCLUDED_EXTENSIONS) get asked for a content-derived filename,
    used to build destination_subpath instead of the original name. Kept as
    two separate flags rather than one, because they carry different
    reliability: the text path reads real extracted text (a PDF's actual
    words), while the vision path is reading pixels - reliable for printed
    text, much less so for handwriting, where a specific-sounding wrong
    name is a real, observed failure mode. Either way, nothing is trusted
    blindly: it goes through the same taxonomy-style sanitization as
    everything else the model returns before it can affect a real path, and
    a rejected/missing suggestion just keeps the original filename rather
    than failing the whole suggestion.

    flag_handwriting, vision-only like suggest_filenames_vision, asks the
    vision model to additionally say whether it sees actual handwriting
    (not printed/typed text). When it does, the normal category/rename
    logic is bypassed entirely and the file is routed to a fixed
    "Needs Review/Handwriting" folder instead - handwriting is exactly the
    case where a specific-sounding, confidently wrong guess is a real
    observed failure mode (see suggest_filenames_vision above), so rather
    than trusting a category or filename read off it, the file is set aside
    for a human to look at directly.
    """

    def __init__(
        self,
        model: str,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        vision_model: str | None = None,
        suggest_filenames_text: bool = False,
        suggest_filenames_vision: bool = False,
        flag_handwriting: bool = False,
    ):
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.vision_model = vision_model
        self.suggest_filenames_text = suggest_filenames_text
        self.suggest_filenames_vision = suggest_filenames_vision
        self.flag_handwriting = flag_handwriting

    def check_ready(self) -> None:
        try:
            ollama_client.ensure_model_available(self.model, timeout_seconds=self.timeout_seconds)
            if self.vision_model:
                ollama_client.ensure_model_available(self.vision_model, timeout_seconds=self.timeout_seconds)
        except OllamaError as e:
            raise ClassifierUnavailable(str(e)) from e

    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        if not record.content_snippet and record.page_image and self.vision_model:
            return self._classify_image(record, taxonomy, record.page_image)

        if self.vision_model and record.extension.lower() in _IMAGE_EXTENSIONS:
            image_bytes = _read_image_bytes(record.path)
            if image_bytes is not None:
                return self._classify_image(record, taxonomy, image_bytes)

        return self._classify_text(record, taxonomy)

    def _classify_text(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        want_rename = wants_filename_suggestion(record, self.suggest_filenames_text)
        prompt = prompts.render(taxonomy, record, suggest_filename=want_rename)

        parsed, error = _with_retry(
            lambda: ollama_client.classify_json(self.model, prompt, timeout_seconds=self.timeout_seconds)
        )
        if error is not None:
            return _unsorted_failure(f"ollama classification failed: {error}")

        return self._suggestion_from(parsed, record, taxonomy, want_rename)

    def _classify_image(self, record: FileRecord, taxonomy: dict[str, str], image_bytes: bytes) -> Suggestion:
        want_rename = wants_filename_suggestion(record, self.suggest_filenames_vision)
        prompt = prompts.render_image(
            taxonomy, record, suggest_filename=want_rename, ask_handwriting=self.flag_handwriting
        )

        parsed, error = _with_retry(
            lambda: ollama_client.classify_image(
                self.vision_model, prompt, image_bytes, timeout_seconds=self.timeout_seconds
            )
        )
        if error is not None:
            return _unsorted_failure(f"ollama vision classification failed: {error}")

        suggestion = self._suggestion_from(parsed, record, taxonomy, want_rename)
        suggestion = _discount_vision_confidence(suggestion)

        contains_handwriting = self.flag_handwriting and isinstance(parsed, dict) and parsed.get("contains_handwriting") is True
        if contains_handwriting:
            # _flag_for_handwriting_review sets its own confidence=1.0
            # regardless of what's passed in - the discount above only
            # affects the "tentative read" percentage quoted in its reason
            # text, which is the right place for it (a more honest number),
            # not the routing decision's own confidence.
            return _flag_for_handwriting_review(record, suggestion)

        return suggestion

    def _suggestion_from(self, parsed, record: FileRecord, taxonomy: dict[str, str], want_rename: bool) -> Suggestion:
        if not isinstance(parsed, dict):
            return _unsorted(f"ollama returned valid JSON that wasn't an object: {parsed!r}")

        category = parsed.get("category")
        confidence = parsed.get("confidence")
        reason = parsed.get("reason")

        if not isinstance(category, str) or category not in taxonomy:
            return _unsorted(f"ollama proposed category {category!r}, which isn't in your configured taxonomy")

        if not isinstance(confidence, Real) or not 0.0 <= confidence <= 1.0:
            return _unsorted(f"ollama returned a malformed confidence value: {confidence!r}")

        if not isinstance(reason, str) or not reason:
            reason = f"ollama classified this as {category!r}"

        # Only look at suggested_filename at all when we actually asked for
        # it - ignoring it otherwise means a model that includes one anyway
        # (unrequested, or for an excluded extension) can never sneak a
        # rename through.
        suggested_filename = None
        if want_rename:
            suggested_filename = _sanitize_filename(parsed.get("suggested_filename"), record.path.stem)

        filename = f"{suggested_filename}{record.extension}" if suggested_filename else record.path.name

        return Suggestion(
            category=category,
            destination_subpath=f"{category}/{filename}",
            confidence=float(confidence),
            reason=reason,
            suggested_filename=suggested_filename,
        )

    def disambiguate_filenames(
        self, record_a: FileRecord, record_b: FileRecord
    ) -> tuple[str | None, str | None]:
        # Gated on suggest_filenames_text, not a separate flag - this is a
        # refinement of that same "rename based on content" behavior, not a
        # new capability, so it should have zero effect (and cost no extra
        # calls) for anyone who hasn't opted into renaming at all. Requires
        # real content_snippet on both sides - a vision-only pair never
        # reaches this: planner.py only calls it on a destination collision,
        # and content_snippet is also what feeds duplicate-detection, so in
        # practice this only ever fires for text-classified files anyway.
        if not self.suggest_filenames_text:
            return None, None
        if record_a.extension.lower() in _RENAME_EXCLUDED_EXTENSIONS:
            return None, None
        if record_b.extension.lower() in _RENAME_EXCLUDED_EXTENSIONS:
            return None, None
        if not record_a.content_snippet or not record_b.content_snippet:
            return None, None

        prompt = prompts.render_disambiguation(record_a, record_b)
        try:
            parsed = ollama_client.classify_json(self.model, prompt, timeout_seconds=self.timeout_seconds)
        except OllamaError:
            return None, None
        if not isinstance(parsed, dict):
            return None, None

        name_a = _sanitize_filename(parsed.get("filename_a"), record_a.path.stem)
        name_b = _sanitize_filename(parsed.get("filename_b"), record_b.path.stem)
        return name_a, name_b


class HybridClassifier(Classifier):
    """Tries a fast, free classifier first; only falls through to a slower,
    costlier fallback when the fast one has nothing to say (confidence 0.0).

    Meant for RuleBasedClassifier in front of OllamaClassifier: extension
    rules answer a real fraction of files (zips, installers, unambiguous
    images) instantly and for free, so there's no reason to pay for an LLM
    call - or even a cache lookup - on those. The LLM is only ever consulted
    for the files rules can't confidently place.

    Note: when a vision_model is configured, wrap the fast classifier in
    DeferringClassifier first (see below) - otherwise RuleBasedClassifier's
    confident, extension-only "any .jpg/.png -> Images/Photos" rule always
    wins here, and the vision model (and anything gated on it, like
    suggest_filenames_vision or flag_handwriting) never runs at all for an
    ordinary image file.
    """

    def __init__(self, fast: Classifier, fallback: Classifier):
        self.fast = fast
        self.fallback = fallback

    def check_ready(self) -> None:
        self.fast.check_ready()
        self.fallback.check_ready()

    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        suggestion = self.fast.classify(record, taxonomy)
        if suggestion.confidence > 0.0:
            return suggestion
        return self.fallback.classify(record, taxonomy)

    def disambiguate_filenames(
        self, record_a: FileRecord, record_b: FileRecord
    ) -> tuple[str | None, str | None]:
        # Same fast-then-fallback shape as classify(): RuleBasedClassifier
        # never has an opinion here (always (None, None)), so without this
        # override the base Classifier.disambiguate_filenames no-op would
        # win by inheritance and the real, LLM-backed fallback underneath
        # CachingClassifier would never be reached at all.
        name_a, name_b = self.fast.disambiguate_filenames(record_a, record_b)
        if name_a or name_b:
            return name_a, name_b
        return self.fallback.disambiguate_filenames(record_a, record_b)


class DeferringClassifier(Classifier):
    """Wraps a fast classifier (RuleBasedClassifier) so any record for which
    `wants_fallback(record)` is true skips straight to whatever fallback
    sits above this in a HybridClassifier composition, instead of letting
    the fast classifier's confident-but-context-blind rule win first.

    Used wherever a real content signal exists that the fast rule-based
    classifier has no way to take into account - see
    wants_vision_classification (an ordinary image file, or a scanned PDF
    rendered to an image - without this, suggest_filenames_vision and
    flag_handwriting are dead code for exactly the files they exist to help
    with) and wants_content_aware_classification (an archive whose listing
    was successfully peeked - without this, a zip full of photos always
    lands in Code/Archives regardless of what's actually inside).

    Reports a fake confidence-0.0 Suggestion when deferring, not because the
    fast classifier is actually unsure - confidence 0.0 is simply the
    signal HybridClassifier already uses to mean "ask the fallback
    instead", so reusing it here is what lets this redirect control flow
    without HybridClassifier needing to know anything about vision or
    archives itself.
    """

    def __init__(self, inner: Classifier, wants_fallback: Callable[[FileRecord], bool]):
        self.inner = inner
        self.wants_fallback = wants_fallback

    def check_ready(self) -> None:
        self.inner.check_ready()

    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        if self.wants_fallback(record):
            return _unsorted("deferring to a more content-aware classifier")
        return self.inner.classify(record, taxonomy)

    def disambiguate_filenames(
        self, record_a: FileRecord, record_b: FileRecord
    ) -> tuple[str | None, str | None]:
        return self.inner.disambiguate_filenames(record_a, record_b)


# One retry, not several: most of the Ollama flakiness actually observed
# (a slow model warm-up, a dropped connection) clears on a second attempt;
# a file that fails twice in a row is more likely a genuine, non-transient
# problem, and repeatedly hammering an already-struggling local server
# doesn't help it recover.
_RETRY_ATTEMPTS = 2


def _with_retry(call: Callable[[], dict]) -> tuple[dict | None, OllamaError | None]:
    last_error: OllamaError | None = None
    for _ in range(_RETRY_ATTEMPTS):
        try:
            return call(), None
        except OllamaError as e:
            last_error = e
    return None, last_error


def _unsorted(reason: str) -> Suggestion:
    return Suggestion(category="Unsorted", destination_subpath="", confidence=0.0, reason=reason)


def _unsorted_failure(reason: str) -> Suggestion:
    return Suggestion(category="Unsorted", destination_subpath="", confidence=0.0, reason=reason, failed=True)


def _discount_vision_confidence(suggestion: Suggestion) -> Suggestion:
    if suggestion.confidence <= 0.0:
        return suggestion  # nothing to discount on an already-failed/no-match result
    return replace(suggestion, confidence=suggestion.confidence * _VISION_CONFIDENCE_DISCOUNT)


def _flag_for_handwriting_review(record: FileRecord, tentative: Suggestion) -> Suggestion:
    # Confidence is forced to 1.0 - not a claim about the category (that
    # guess is exactly what's being distrusted), but about the routing
    # decision itself: we're certain this needs a human look, so it must
    # never get silently dropped by planner.py's confidence_threshold
    # filtering the way a genuinely low-confidence guess would be. The
    # original filename is always kept (suggested_filename=None) - a
    # handwriting-derived rename is the least reliable part of all.
    return Suggestion(
        category=HANDWRITING_REVIEW_CATEGORY,
        destination_subpath=f"{HANDWRITING_REVIEW_CATEGORY}/{record.path.name}",
        confidence=1.0,
        reason=(
            f"the vision model detected handwriting, which it reads less reliably than "
            f"printed text - routed here for manual review instead of trusting its guess "
            f"(tentative read: {tentative.category!r} at {tentative.confidence:.0%})"
        ),
        suggested_filename=None,
    )


def _read_image_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _sanitize_filename(raw, original_stem: str) -> str | None:
    # A bad suggested_filename should degrade to "keep the original name",
    # not sink the whole (otherwise possibly good) category/confidence/
    # reason - unlike category/confidence, which invalidate the entire
    # suggestion, this is a nice-to-have that fails independently.
    if not isinstance(raw, str):
        return None
    name = raw.strip()
    if not name or name in (".", ".."):
        return None
    if "/" in name or "\\" in name or "\x00" in name:
        return None
    if len(name) > _MAX_SUGGESTED_FILENAME_LENGTH:
        return None
    # Reject a "rename" that still embeds the original name/hash rather
    # than actually replacing it (e.g. "1752159791583.jpg" ->
    # "Personal_Document_1752159791583", or "_20260525_035904.JPG" ->
    # "Math Problem - 20260525_035904") - both observed in practice, not
    # hypothetical. Checked per alphanumeric token of the original stem,
    # not the whole stem verbatim - a model that drops a separator (the
    # leading "_" in the second example) still counts as reusing the ID,
    # even though it's no longer an exact substring of the stem as a whole.
    # Each token is still length-gated so this doesn't false-positive on
    # short, ordinary stems (e.g. "1" or "Case 34") that could coincidentally
    # recur in a good suggestion for unrelated reasons.
    lowered_name = name.lower()
    for token in re.split(r"[^a-z0-9]+", original_stem.lower()):
        if len(token) >= _MIN_STEM_LENGTH_TO_CHECK_REUSE and token in lowered_name:
            return None
    return name
