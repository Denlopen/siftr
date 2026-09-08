"""Suggest a category + destination for a FileRecord.

Routing is decided once, up front, by route_for() - a pure function of the
record and your config that says which strategies may answer, in order.
Resolvers then execute that route; the first one with an answer wins.

This used to be implicit in how a stack of decorator classes was nested,
which meant the policy lived in a shape nothing stated out loud. It went
wrong exactly the way that arrangement invites: a deferral layer wrapped
one level too high, so a user's own filename rule was silently skipped in
favour of the LLM. Making the route data means you can print it, test it,
and - crucially - key a cache on it instead of guessing what the
classifier is about to do.
"""

from __future__ import annotations

import fnmatch
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from numbers import Real
from pathlib import Path

from siftr.ai import ollama_client, prompts
from siftr.ai.ollama_client import DEFAULT_TIMEOUT_SECONDS, OllamaError
from siftr.config import Config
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
    # Archives, for a different reason than the code above: not that the
    # name is load-bearing, but that there is nothing to base a new one on.
    # All an archive offers is a listing of the names inside it, and a
    # rename derived from that is worse than the name it replaces -
    # observed directly, "project-src.zip" became "Archive README.zip",
    # trading the one meaningful word in the name for the title of a file
    # that happened to be inside.
    ".zip", ".tar", ".gz", ".tgz", ".rar", ".7z",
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
    """Whether this record should be read as pixels rather than text - a
    rendered page from a text-less PDF, or an image file's own content.

    Consulted by route_for() alone, and the answer it gives *is* the
    decision. It used to be called a second time by the cache, to guess
    what classify() was about to choose; the two could disagree, and did.
    Nothing predicts any more.
    """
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


class Strategy(StrEnum):
    """A way of deciding a category. Recorded on every Suggestion, so
    `siftr taxonomy test` can show which path actually answered rather
    than only what it said - the missing diagnostic that would have made
    the shadowed-custom-rule bug obvious at a glance."""

    CUSTOM_RULE = "custom_rule"
    EXTENSION = "extension"
    TEXT_LLM = "text_llm"
    VISION_LLM = "vision_llm"


@dataclass(frozen=True)
class Route:
    """How one record will be classified, settled before anything runs.

    `strategies` is ordered: each is asked in turn and the first with an
    answer wins. A strategy that shouldn't apply is simply absent, rather
    than present-and-then-skipped, which is what the old DeferringClassifier
    faked by returning a zero-confidence result it didn't believe.

    `wants_rename` and `flag_handwriting` are settled here too, once. The
    cache keys on this exact object and the dispatcher executes it, so the
    two can no longer disagree about what was going to happen - which is
    precisely how a text-derived answer used to end up cached under a
    vision key.
    """

    strategies: tuple[Strategy, ...]
    wants_rename: bool = False
    flag_handwriting: bool = False


def route_for(record: FileRecord, config: Config) -> Route:
    """Pure: no I/O, no network, no filesystem. Cheap enough to call twice
    (once to build a cache key, once to classify) and safe to assert on
    directly in tests."""
    llm: Strategy | None = None
    if config.classifier_backend == "ollama":
        llm = (
            Strategy.VISION_LLM
            if wants_vision_classification(record, config.classifier_vision_model)
            else Strategy.TEXT_LLM
        )

    strategies: list[Strategy] = []
    if config.custom_rules:
        # Always first: a rule you configured yourself should never lose to
        # a generic built-in guess, and should never cost an LLM call.
        strategies.append(Strategy.CUSTOM_RULE)
    if not _content_would_beat_the_extension(record, config, llm):
        strategies.append(Strategy.EXTENSION)
    if llm is not None:
        strategies.append(llm)

    suggest_filenames = (
        config.classifier_suggest_filenames_vision
        if llm is Strategy.VISION_LLM
        else config.classifier_suggest_filenames_text
    )
    return Route(
        strategies=tuple(strategies),
        wants_rename=wants_filename_suggestion(record, suggest_filenames),
        flag_handwriting=config.classifier_flag_handwriting and llm is Strategy.VISION_LLM,
    )


def _content_would_beat_the_extension(record: FileRecord, config: Config, llm: Strategy | None) -> bool:
    """Whether to leave the extension rules out of the route entirely.

    They're confident and context-blind: ".jpg -> Images/Photos" wins
    before anything looks at the actual pixels, and ".zip -> Code/Archives"
    wins over a peeked listing showing a photo dump. Where a real look at
    the content is available and would know better, the extension rules
    simply don't get offered.

    Only meaningful when there is something to defer *to* - under
    `backend: rules` the extension rules are all there is, so they always
    run, exactly as before.
    """
    if llm is None:
        return False
    return wants_vision_classification(
        record, config.classifier_vision_model
    ) or wants_content_aware_classification(record)


@dataclass
class Suggestion:
    category: str
    destination_subpath: str
    confidence: float
    reason: str
    suggested_filename: str | None = None
    route: Strategy | None = None  # which strategy actually answered
    # True only for a genuine technical failure (Ollama unreachable, timed
    # out, or returned something unparseable) - distinct from confidence 0.0
    # meaning "the model looked and nothing fit confidently enough", which
    # planner.py should never report as an error. See _unsorted_failure().
    failed: bool = False


class ClassifierUnavailable(Exception):
    """Raised by check_ready() when the backend can't currently classify
    anything at all (e.g. Ollama unreachable, or the model isn't pulled).
    Meant to be checked once, up front, so a whole run doesn't have to fail
    file-by-file (each one silently becoming a dropped, below-threshold
    suggestion) before the user notices something is wrong.
    """


@dataclass(frozen=True)
class Abstained:
    """A resolver declining to answer, so the next strategy gets its turn.

    Its own type rather than a zero-confidence Suggestion. That sentinel
    meant four different things at once - no rule matched, matched but
    misconfigured, deliberately deferring, and the model genuinely unsure -
    and it worked only because abstention happened to occur exclusively in
    links that had a successor. "Correct by accident of ordering" is not a
    property worth keeping.

    is_problem separates "nothing here for me to match" from "I matched
    something and your configuration is wrong". That's what lets the
    dispatcher report the explanation you can actually act on: a custom
    rule pointing at a category you never created used to explain itself
    carefully and then have that explanation thrown away on the way to the
    LLM.
    """

    reason: str | None = None
    is_problem: bool = False

    @classmethod
    def no_match(cls, reason: str | None = None) -> Abstained:
        return cls(reason=reason)

    @classmethod
    def problem(cls, reason: str) -> Abstained:
        return cls(reason=reason, is_problem=True)


Resolution = Suggestion | Abstained


class Resolver(ABC):
    """One strategy for deciding a category."""

    @abstractmethod
    def resolve(self, record: FileRecord, taxonomy: dict[str, str], route: Route) -> Resolution:
        """Answer, or return an Abstained so the next strategy is asked.
        Never raises for an unrecognized file."""

    def check_ready(self) -> None:
        """Raise ClassifierUnavailable if this strategy can't run at all.
        Default: always ready - only a strategy with an external dependency
        (Ollama) needs to override this."""

    def disambiguate_filenames(
        self, record_a: FileRecord, record_b: FileRecord
    ) -> tuple[str | None, str | None]:
        """Called by planner.py only when two proposals in the same batch
        collided on the same destination filename - a chance to name them so
        their difference is clear (a draft vs a final version) instead of
        falling back to a meaningless numeric suffix. Default: no opinion.
        Only a resolver that can read real content overrides this."""
        return None, None


class Classifier(ABC):
    """What planner.py sees: something that turns a record into exactly one
    Suggestion. RoutingClassifier is the real implementation; this stays
    abstract so tests can substitute a scripted one."""

    @abstractmethod
    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        """Never raises for an unrecognized file - return a confidence-0.0
        Suggestion instead, and let planner.py decide whether to surface it."""

    def check_ready(self) -> None:
        """Raise ClassifierUnavailable if this backend can't currently
        classify anything. Default: always ready."""

    def disambiguate_filenames(
        self, record_a: FileRecord, record_b: FileRecord
    ) -> tuple[str | None, str | None]:
        return None, None


class RoutingClassifier(Classifier):
    """Executes a Route: asks each strategy in turn, first answer wins.

    All the control flow that used to be spread across a nest of
    HybridClassifier and DeferringClassifier instances is this one loop,
    driven by data that route_for() produced and anyone can print.
    """

    def __init__(self, config: Config, resolvers: dict[Strategy, Resolver]):
        self.config = config
        self.resolvers = resolvers

    def check_ready(self) -> None:
        for resolver in self._unique_resolvers():
            resolver.check_ready()

    def _unique_resolvers(self) -> list[Resolver]:
        # One resolver is deliberately registered under more than one
        # strategy - the Ollama one answers for both TEXT_LLM and
        # VISION_LLM, since which of the two applies is the route's call,
        # not a reason to build two of it. Everything that walks the table
        # rather than following a route has to account for that, or it
        # pings the same Ollama server twice per readiness check and can
        # spend two LLM calls where one was asked for.
        unique: list[Resolver] = []
        for resolver in self.resolvers.values():
            if not any(resolver is seen for seen in unique):
                unique.append(resolver)
        return unique

    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        return self.classify_routed(record, taxonomy, route_for(record, self.config))

    def classify_routed(self, record: FileRecord, taxonomy: dict[str, str], route: Route) -> Suggestion:
        """Split out so a caller that already computed the route - the
        cache, which needs it for its key - hands back that very route
        rather than recomputing one that might differ."""
        explanation: str | None = None
        explained_a_problem = False

        for strategy in route.strategies:
            resolver = self.resolvers.get(strategy)
            if resolver is None:
                continue

            outcome = resolver.resolve(record, taxonomy, route)
            if isinstance(outcome, Suggestion):
                return replace(outcome, route=strategy)

            if not outcome.reason:
                continue
            # A "your config is wrong" explanation always outranks a bare
            # "nothing matched", and the earliest one wins: strategies run
            # most-specific first, so a misconfigured rule you wrote
            # yourself is what you want to hear about.
            #
            # Among plain misses it's the other way round - the *last* one
            # speaks. "no custom rule matched" is nearly content-free next
            # to "no rule for extension '.docx'", and the later strategy is
            # the one that got closest to having an answer.
            if outcome.is_problem:
                if not explained_a_problem:
                    explanation, explained_a_problem = outcome.reason, True
            elif not explained_a_problem:
                explanation = outcome.reason

        return _unsorted(explanation or "nothing in your taxonomy matched this file")

    def disambiguate_filenames(
        self, record_a: FileRecord, record_b: FileRecord
    ) -> tuple[str | None, str | None]:
        for resolver in self._unique_resolvers():
            name_a, name_b = resolver.disambiguate_filenames(record_a, record_b)
            if name_a or name_b:
                return name_a, name_b
        return None, None


class ExtensionResolver(Resolver):
    """Pure extension -> taxonomy-key matching. No AI, no network."""

    def resolve(self, record: FileRecord, taxonomy: dict[str, str], route: Route) -> Resolution:
        category = self._match_category(record)

        if category is None:
            return Abstained.no_match(f"no rule for extension {record.extension!r}")

        if category not in taxonomy:
            return Abstained.problem(
                f"rule suggested {category!r}, but it isn't in your configured taxonomy"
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


class CustomRuleResolver(Resolver):
    """User-defined filename-glob rules (config's custom_rules), so a
    pattern you already know cold (e.g. "*.ics" -> Calendar) never has to
    wait for or pay for an LLM call.

    Uses the exact same fnmatch glob syntax as config's ignore_patterns, so
    there's only one pattern language in this whole tool to learn. Matches
    on the filename only, never content - the entire point is a free,
    extraction-free decision, the same reason the extension rules never
    look past the extension either.

    Rules are checked in the order they're configured; the first match
    wins. A pattern naming a category that isn't (or isn't yet) in your
    taxonomy abstains with an explanation rather than being rejected at
    config-load time, so you can define a rule before adding its category
    without an error - and unlike before, that explanation now actually
    reaches you when nothing else answers either.
    """

    def __init__(self, rules: list[tuple[str, str]]):
        self.rules = rules

    def resolve(self, record: FileRecord, taxonomy: dict[str, str], route: Route) -> Resolution:
        name = record.path.name
        for pattern, category in self.rules:
            if not fnmatch.fnmatch(name, pattern):
                continue
            if category not in taxonomy:
                return Abstained.problem(
                    f"custom rule {pattern!r} suggested {category!r}, but it isn't in your configured taxonomy"
                )
            return Suggestion(
                category=category,
                destination_subpath=f"{category}/{name}",
                confidence=1.0,
                reason=f"filename matches your custom rule {pattern!r}",
            )
        return Abstained.no_match("no custom rule matched")


class OllamaResolver(Resolver):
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
    ):
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.vision_model = vision_model
        # Kept only to gate disambiguate_filenames, which planner.py calls
        # per *pair* of colliding proposals rather than per record - so
        # there's no Route in hand to read it from. Everything else that
        # used to be a field here (which model to ask, whether to request a
        # rename, whether to ask about handwriting) now lives on the Route,
        # settled once, where the cache can key on the same values.
        self.suggest_filenames_text = suggest_filenames_text

    def check_ready(self) -> None:
        try:
            ollama_client.ensure_model_available(self.model, timeout_seconds=self.timeout_seconds)
            if self.vision_model:
                ollama_client.ensure_model_available(self.vision_model, timeout_seconds=self.timeout_seconds)
        except OllamaError as e:
            raise ClassifierUnavailable(str(e)) from e

    def resolve(self, record: FileRecord, taxonomy: dict[str, str], route: Route) -> Resolution:
        if Strategy.VISION_LLM in route.strategies:
            return self._resolve_image(record, taxonomy, route)
        return self._resolve_text(record, taxonomy, route)

    def _resolve_text(self, record: FileRecord, taxonomy: dict[str, str], route: Route) -> Resolution:
        prompt = prompts.render(taxonomy, record, suggest_filename=route.wants_rename)

        parsed, error = _with_retry(
            lambda: ollama_client.classify_json(self.model, prompt, timeout_seconds=self.timeout_seconds)
        )
        if error is not None:
            return _unsorted_failure(f"ollama classification failed: {error}")

        return self._suggestion_from(parsed, record, taxonomy, route.wants_rename)

    def _resolve_image(self, record: FileRecord, taxonomy: dict[str, str], route: Route) -> Resolution:
        image_bytes = record.page_image or _read_image_bytes(record.path)
        if image_bytes is None:
            # Deliberately a failure rather than a silent fall back to a
            # filename-only text guess. scanner.build_record already read
            # this file's first bytes to fingerprint it, so unreadable
            # *now* means it genuinely vanished since the scan - worth
            # reporting and retrying next run, not worth papering over with
            # a weaker answer cached under a key that claims the pixels
            # were read.
            return _unsorted_failure(f"could not read {record.path.name} to look at it")

        prompt = prompts.render_image(
            taxonomy, record, suggest_filename=route.wants_rename, ask_handwriting=route.flag_handwriting
        )

        parsed, error = _with_retry(
            lambda: ollama_client.classify_image(
                self.vision_model, prompt, image_bytes, timeout_seconds=self.timeout_seconds
            )
        )
        if error is not None:
            return _unsorted_failure(f"ollama vision classification failed: {error}")

        outcome = self._suggestion_from(parsed, record, taxonomy, route.wants_rename)
        if isinstance(outcome, Abstained):
            return outcome
        suggestion = _discount_vision_confidence(outcome)

        contains_handwriting = (
            route.flag_handwriting and isinstance(parsed, dict) and parsed.get("contains_handwriting") is True
        )
        if contains_handwriting:
            # _flag_for_handwriting_review sets its own confidence=1.0
            # regardless of what's passed in - the discount above only
            # affects the "tentative read" percentage quoted in its reason
            # text, which is the right place for it (a more honest number),
            # not the routing decision's own confidence.
            return _flag_for_handwriting_review(record, suggestion)

        return suggestion

    def _suggestion_from(
        self, parsed, record: FileRecord, taxonomy: dict[str, str], want_rename: bool
    ) -> Resolution:
        if not isinstance(parsed, dict):
            return Abstained.problem(f"ollama returned valid JSON that wasn't an object: {parsed!r}")

        category = parsed.get("category")
        confidence = parsed.get("confidence")
        reason = parsed.get("reason")

        if not isinstance(category, str) or category not in taxonomy:
            return Abstained.problem(
                f"ollama proposed category {category!r}, which isn't in your configured taxonomy"
            )

        if not isinstance(confidence, Real) or not 0.0 <= confidence <= 1.0:
            return Abstained.problem(f"ollama returned a malformed confidence value: {confidence!r}")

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
