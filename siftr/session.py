"""The workflow both interfaces drive: scan, plan, record decisions, execute.

interfaces/cli.py and interfaces/web.py had each grown their own copy of
this - the same classifier composition, the same scan -> enrich -> filter
-> plan loop, the same dismissal and correction logging. The duplication
was deliberate (neither interface should import the other) but it kept
billing us: a change to the dismissal key broke both copies, and a fix to
the classifier composition had to be made twice, in parallel, correctly.

The principle was right and the conclusion wasn't. The alternative to
duplicating an interface's internals isn't sharing them - it's a layer
underneath both. Interfaces keep what actually differs between a terminal
and a browser: prompting, printing, routing, JSON. Everything here is what
siftr *does*, and there is one of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from collections.abc import Callable, Iterator

from siftr.config import Config
from siftr.core import executor, planner, scanner
from siftr.core.classifier import (
    Classifier,
    CustomRuleResolver,
    ExtensionResolver,
    OllamaResolver,
    Resolver,
    RoutingClassifier,
    Strategy,
)
from siftr.core.executor import ExecutionReport
from siftr.core.undo import undo_batch, undo_last
from siftr.models import BatchSummary, Correction, DismissedFile, Plan, Proposal
from siftr.storage.cache import CachingResolver, ClassificationCache
from siftr.storage.corrections import CorrectionLog
from siftr.storage.dismissed import DismissalLog
from siftr.storage.extraction_cache import ExtractionCache, cached_enrich
from siftr.storage.extraction_cache import make_key as content_identity_key
from siftr.storage.journal import Journal

_CONFIG_DIR = Path("~/.config/siftr").expanduser()


@dataclass(frozen=True)
class StoragePaths:
    """Where everything siftr remembers lives.

    One object instead of five loose constants, so a caller can't wire up
    four of the five correctly and silently point the fifth at the real
    file during a test.
    """

    journal: Path
    classification_cache: Path
    extraction_cache: Path
    corrections: Path
    dismissals: Path

    @classmethod
    def default(cls) -> StoragePaths:
        return cls(
            journal=_CONFIG_DIR / "journal.jsonl",
            classification_cache=_CONFIG_DIR / "classify_cache.jsonl",
            extraction_cache=_CONFIG_DIR / "extraction_cache.jsonl",
            corrections=_CONFIG_DIR / "corrections.jsonl",
            dismissals=_CONFIG_DIR / "dismissed.jsonl",
        )


@dataclass
class DirectoryResult:
    """One watch dir's outcome. Either it was planned or it couldn't be
    read - never both, and never neither."""

    watch_dir: Path
    plan: Plan | None = None
    error: str | None = None
    skipped_rejected: int = 0


def build_classifier(config: Config, cache_path: Path) -> Classifier:
    """Assemble the resolver table. Which strategies apply to a given file,
    and in what order, is decided per record by classifier.route_for() -
    not by how these are wired together.

    That distinction is the whole point. This function used to nest a stack
    of decorator classes whose ordering silently *was* the policy, and one
    layer wrapping one level too high meant a user's own filename rule was
    skipped in favour of the LLM. There is no ordering to get wrong here
    any more.
    """
    resolvers: dict[Strategy, Resolver] = {Strategy.EXTENSION: ExtensionResolver()}

    if config.custom_rules:
        resolvers[Strategy.CUSTOM_RULE] = CustomRuleResolver(config.custom_rules)

    if config.classifier_backend == "ollama":
        llm = CachingResolver(
            OllamaResolver(
                config.classifier_model,
                timeout_seconds=config.classifier_timeout_seconds,
                vision_model=config.classifier_vision_model,
                suggest_filenames_text=config.classifier_suggest_filenames_text,
            ),
            ClassificationCache(cache_path),
            config.classifier_model,
            config.classifier_vision_model,
        )
        # One instance under both keys: which of the two the route picks is
        # route_for()'s call, made once per record.
        resolvers[Strategy.TEXT_LLM] = llm
        resolvers[Strategy.VISION_LLM] = llm

    return RoutingClassifier(config, resolvers)


class Session:
    """One run's worth of siftr, driven by whichever interface is in front.

    Cheap to construct: the classifier (and the classification cache it
    reads) is built on first use, so an interface that only needs to log a
    decision doesn't pay to load a cache it will never consult.
    """

    def __init__(self, config: Config | None = None, paths: StoragePaths | None = None):
        # config is optional on purpose: undo(), batches() and
        # corrections_summary() read only what siftr has already written,
        # and must keep working when the config is missing or broken. You
        # should always be able to reverse a batch you already ran, even
        # if you've since edited your taxonomy into something unloadable.
        self._config = config
        self.paths = paths or StoragePaths.default()
        self._classifier: Classifier | None = None

    @property
    def config(self) -> Config:
        if self._config is None:
            raise ValueError("this Session was created without a config - it can only read past runs")
        return self._config

    @property
    def classifier(self) -> Classifier:
        if self._classifier is None:
            self._classifier = build_classifier(self.config, self.paths.classification_cache)
        return self._classifier

    def check_ready(self) -> None:
        """Raises ClassifierUnavailable if the backend can't classify
        anything at all - checked once, up front, so a whole run doesn't
        fail file-by-file before anyone notices."""
        self.classifier.check_ready()

    def scan(
        self,
        *,
        show_all: bool = False,
        include_rejected: bool = False,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> Iterator[DirectoryResult]:
        """Plan each configured watch dir, yielding as each one finishes.

        A generator on purpose. The CLI reviews and executes one directory
        at a time and can stop early, and scanning the rest eagerly would
        spend minutes of LLM time on directories the user never looks at.
        The web wants them all, and just exhausts it. Neither has to
        reimplement the per-directory work to get the loop it wants.
        """
        dismissed_keys = set() if include_rejected else DismissalLog(self.paths.dismissals).dismissed_keys()
        build_threshold = 0.0 if show_all else self.config.confidence_threshold
        extraction_cache = ExtractionCache(self.paths.extraction_cache)

        for watch_dir in self.config.watch_dirs:
            try:
                scanned = scanner.scan(watch_dir, self.config.ignore_patterns)
            except scanner.WatchDirNotFound as e:
                # One misconfigured watch_dir (a typo, a moved or deleted
                # folder) must never look identical to "nothing to
                # organize" - report it and keep going with the rest.
                yield DirectoryResult(watch_dir=watch_dir, error=str(e))
                continue

            records = [cached_enrich(record, extraction_cache) for record in scanned]
            records, skipped = _drop_dismissed(records, dismissed_keys)

            plan = planner.build_plan(
                records,
                watch_dir,
                self.classifier,
                self.config.taxonomy,
                build_threshold,
                max_workers=self.config.classifier_max_concurrency,
                on_progress=on_progress if records else None,
            )
            yield DirectoryResult(watch_dir=watch_dir, plan=plan, skipped_rejected=skipped)

    def execute(self, plan: Plan) -> ExecutionReport:
        return executor.execute(plan, Journal(self.paths.journal))

    def record_dismissal(self, proposal: Proposal) -> None:
        """Remember a [n]o so the same file isn't re-proposed every run.

        The record is built by scanner.build_record, not by hand, so this
        key is computed from exactly the fields the scanner will compute
        next run - content_sample included. A hand-rolled FileRecord
        missing one of them silently stops matching, and the dismissal
        just never fires again.
        """
        try:
            record = scanner.build_record(proposal.source)
        except OSError:
            return  # gone already somehow - nothing to remember

        DismissalLog(self.paths.dismissals).append(
            DismissedFile(
                key=content_identity_key(record),
                source_name=proposal.source.name,
                category=proposal.category,
                timestamp=datetime.now(),
            )
        )

    def record_correction(self, proposal: Proposal, watch_dir: Path) -> None:
        """Log an [e]dit that changed which taxonomy category a file landed
        in. Only a genuine category correction is worth recording - a
        same-category rename, or an edit to somewhere outside the taxonomy
        entirely, says nothing about whether the classification was wrong.
        """
        if proposal.edited_destination is None:
            return
        try:
            relative = proposal.edited_destination.relative_to(watch_dir)
        except ValueError:
            return  # edited to somewhere outside watch_dir entirely

        corrected_category = relative.parent.as_posix()
        if corrected_category == proposal.category or corrected_category not in self.config.taxonomy:
            return

        CorrectionLog(self.paths.corrections).append(
            Correction(
                original_category=proposal.category,
                corrected_category=corrected_category,
                content_snippet=proposal.content_snippet,
                timestamp=datetime.now(),
            )
        )

    def corrections_summary(self) -> list[tuple[tuple[str, str], int, str | None]]:
        return CorrectionLog(self.paths.corrections).summarize()

    def batches(self) -> list[BatchSummary]:
        return Journal(self.paths.journal).list_batches()

    def undo(self, batch_id: str | None = None) -> None:
        """Raises UndoFailed, which the interface reports its own way."""
        journal = Journal(self.paths.journal)
        if batch_id:
            undo_batch(journal, batch_id)
        else:
            undo_last(journal)


def _drop_dismissed(records: list, dismissed_keys: set[str]) -> tuple[list, int]:
    if not dismissed_keys:
        return records, 0
    kept = [r for r in records if content_identity_key(r) not in dismissed_keys]
    return kept, len(records) - len(kept)
