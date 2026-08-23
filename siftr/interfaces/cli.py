"""Interactive terminal approval loop. Talks to core only via Plan/Proposal.

review_plan() mutates each Proposal's .approved / .edited_destination in
place, then run() hands the same Plan to executor.execute(). Nothing in
this module ever calls a move directly - that stays executor.py's job.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import typer

from siftr.config import (
    Config,
    ConfigError,
    add_category,
    add_rule,
    edit_category,
    edit_rule,
    load_config,
    remove_category,
    remove_rule,
)
from siftr.core import executor, planner, scanner
from siftr.core.extractor import enrich
from siftr.core.classifier import (
    Classifier,
    ClassifierUnavailable,
    CustomRuleClassifier,
    DeferringClassifier,
    HANDWRITING_REVIEW_CATEGORY,
    HybridClassifier,
    OllamaClassifier,
    RuleBasedClassifier,
    wants_content_aware_classification,
    wants_vision_classification,
)
from siftr.core.undo import UndoFailed, undo_batch, undo_last
from siftr.models import Correction, DismissedFile, FileRecord, Plan, Proposal
from siftr.storage.cache import CachingClassifier, ClassificationCache
from siftr.storage.corrections import CorrectionLog
from siftr.storage.dismissed import DismissalLog
from siftr.storage.extraction_cache import ExtractionCache, cached_enrich
from siftr.storage.extraction_cache import make_key as content_identity_key
from siftr.storage.journal import Journal

app = typer.Typer()
taxonomy_app = typer.Typer(help="Inspect and test taxonomy categories.")
app.add_typer(taxonomy_app, name="taxonomy")
rules_app = typer.Typer(help="Manage custom filename rules, checked before the LLM.")
app.add_typer(rules_app, name="rules")

_DEFAULT_JOURNAL_PATH = Path("~/.config/siftr/journal.jsonl").expanduser()
_DEFAULT_CACHE_PATH = Path("~/.config/siftr/classify_cache.jsonl").expanduser()
_DEFAULT_EXTRACTION_CACHE_PATH = Path("~/.config/siftr/extraction_cache.jsonl").expanduser()
_DEFAULT_CORRECTIONS_PATH = Path("~/.config/siftr/corrections.jsonl").expanduser()
_DEFAULT_DISMISSALS_PATH = Path("~/.config/siftr/dismissed.jsonl").expanduser()


class ReviewAborted(Exception):
    """Raised on [q]uit. Decisions made before quitting are still honored -
    run() executes whatever was already approved, then stops early."""


def review_plan(
    plan: Plan,
    watch_dir: Path,
    confidence_threshold: float,
    taxonomy: dict[str, str] | None = None,
    correction_log: CorrectionLog | None = None,
    dismissal_log: DismissalLog | None = None,
) -> None:
    approve_all_remaining = False

    for index, proposal in enumerate(plan.proposals, start=1):
        if approve_all_remaining:
            proposal.approved = True
            continue

        _print_proposal(index, len(plan.proposals), proposal, watch_dir, confidence_threshold)

        while True:
            choice = input("[y]es / [n]o / [e]dit / [o]pen / [a]ll remaining / [q]uit > ").strip().lower()

            if choice in ("y", "yes"):
                proposal.approved = True
                break
            if choice in ("n", "no"):
                proposal.approved = False
                if dismissal_log is not None:
                    _log_dismissal(proposal, dismissal_log)
                break
            if choice in ("e", "edit"):
                _edit_destination(proposal, watch_dir)
                proposal.approved = True
                if taxonomy is not None and correction_log is not None:
                    _maybe_log_correction(proposal, watch_dir, taxonomy, correction_log)
                break
            if choice in ("o", "open"):
                _open_file(proposal.source)
                continue  # not a decision - re-prompt for this same proposal
            if choice in ("a", "all"):
                proposal.approved = True
                approve_all_remaining = True
                break
            if choice in ("q", "quit"):
                raise ReviewAborted
            print(f"unrecognized input {choice!r} - try y/n/e/o/a/q")


def _maybe_log_correction(
    proposal: Proposal, watch_dir: Path, taxonomy: dict[str, str], correction_log: CorrectionLog
) -> None:
    # Only a genuine category correction is worth logging - a same-category
    # rename (or an edit that lands outside any configured taxonomy folder
    # entirely, which _edit_destination() never validates) has nothing to
    # say about whether the *classification* was wrong.
    if proposal.edited_destination is None:
        return
    try:
        relative = proposal.edited_destination.relative_to(watch_dir)
    except ValueError:
        return  # edited to somewhere outside watch_dir entirely

    corrected_category = relative.parent.as_posix()
    if corrected_category == proposal.category or corrected_category not in taxonomy:
        return

    correction_log.append(
        Correction(
            original_category=proposal.category,
            corrected_category=corrected_category,
            content_snippet=proposal.content_snippet,
            timestamp=datetime.now(),
        )
    )


def _log_dismissal(proposal: Proposal, dismissal_log: DismissalLog) -> None:
    try:
        stat = proposal.source.stat()
    except OSError:
        return  # gone already somehow - nothing to remember

    # Reuses extraction_cache's exact key shape (not proposal.source itself)
    # so a dismissal recognizes the same file again even from a different
    # watch_dir or after unrelated files nearby were reorganized.
    record = FileRecord(
        path=proposal.source,
        size_bytes=stat.st_size,
        modified_at=datetime.fromtimestamp(stat.st_mtime),
        extension=proposal.source.suffix.lower(),
    )
    dismissal_log.append(
        DismissedFile(
            key=content_identity_key(record),
            source_name=proposal.source.name,
            category=proposal.category,
            timestamp=datetime.now(),
        )
    )


def _print_progress(done: int, total: int) -> None:
    # \r (no trailing newline) so this overwrites in place rather than
    # spamming a line per file - classification can take minutes on a large
    # batch, and a silent terminal makes it impossible to tell a slow run
    # from a hung one.
    print(f"\rclassifying... {done}/{total}", end="", flush=True)


def _print_proposal(index: int, total: int, proposal: Proposal, watch_dir: Path, confidence_threshold: float) -> None:
    flag = " (low confidence)" if proposal.confidence < confidence_threshold else ""
    relative_destination = proposal.destination.relative_to(watch_dir)
    print(f"\n[{index}/{total}] {proposal.source.name}{flag}")
    if proposal.category == HANDWRITING_REVIEW_CATEGORY:
        # A bigger flag than the usual move line - this isn't the model's
        # real category guess, it's a "look at this yourself" routing
        # decision, and it should read differently from an ordinary move.
        print("  FLAGGED FOR REVIEW: vision model detected handwriting")
    print(f"  -> {relative_destination}")
    if proposal.destination.name != proposal.source.name:
        # A suggested rename changes more about the file than a plain move
        # does, so it gets its own explicit line rather than being
        # something you'd only notice by comparing two long paths yourself.
        print(f"  RENAMING to: {proposal.destination.name}")
    if proposal.duplicate_note:
        print(f"  POSSIBLE DUPLICATE: {proposal.duplicate_note}")
    print(f"  reason: {proposal.reason} (confidence {proposal.confidence:.0%})")


def _open_file(path: Path) -> None:
    """Open a file in whatever the OS considers its default application, so
    you can actually look at the real content before deciding - not just
    trust the filename and the model's stated reason. Best-effort: a file
    that vanished, or a platform with no configured opener, prints a
    message instead of raising and derailing the review loop."""
    if not path.exists():
        print(f"  {path} no longer exists - can't open it.")
        return
    try:
        if sys.platform == "darwin":
            _run_detached(["open", str(path)])
        elif sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            _run_detached(["xdg-open", str(path)])
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"  couldn't open {path}: {e}")


def _run_detached(args: list[str]) -> None:
    # The opened app (a browser, an image viewer, ...) inherits our stdout/
    # stderr by default and its own startup chatter (e.g. a benign Chromium
    # warning) bleeds straight into the review loop's terminal output -
    # redirect both away since we only care whether launching it succeeded,
    # never what it prints.
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _edit_destination(proposal: Proposal, watch_dir: Path) -> None:
    raw = input(f"new destination, relative to {watch_dir} (or absolute): ").strip()
    if not raw:
        return
    typed = Path(raw).expanduser()
    proposal.edited_destination = typed if typed.is_absolute() else watch_dir / typed


@app.command()
def run(
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
    show_all: bool = typer.Option(
        False, "--show-all", help="Also review suggestions below the confidence threshold"
    ),
    include_rejected: bool = typer.Option(
        False, "--include-rejected", help="Also re-propose files you've previously rejected with [n]o"
    ),
) -> None:
    """Scan configured dirs, build a plan, review it, execute approved moves."""
    config = load_config(config_path)
    classifier = _build_classifier(config)
    try:
        classifier.check_ready()
    except ClassifierUnavailable as e:
        typer.echo(f"cannot start: {e}", err=True)
        raise typer.Exit(code=1)
    journal = Journal(_DEFAULT_JOURNAL_PATH)
    extraction_cache = ExtractionCache(_DEFAULT_EXTRACTION_CACHE_PATH)
    correction_log = CorrectionLog(_DEFAULT_CORRECTIONS_PATH)
    dismissal_log = DismissalLog(_DEFAULT_DISMISSALS_PATH)
    dismissed_keys = set() if include_rejected else dismissal_log.dismissed_keys()
    build_threshold = 0.0 if show_all else config.confidence_threshold

    any_proposals = False

    for watch_dir in config.watch_dirs:
        try:
            scanned = scanner.scan(watch_dir, config.ignore_patterns)
        except scanner.WatchDirNotFound as e:
            # One misconfigured watch_dir (a typo, a moved/deleted folder)
            # must not silently look identical to "nothing to organize" - say
            # so clearly, and keep going with any other configured watch_dirs
            # rather than aborting the whole run over one bad entry.
            typer.echo(f"\nskipping {watch_dir}: {e}", err=True)
            continue
        records = [cached_enrich(record, extraction_cache) for record in scanned]

        if dismissed_keys:
            kept, skipped = [], 0
            for record in records:
                if content_identity_key(record) in dismissed_keys:
                    skipped += 1
                else:
                    kept.append(record)
            records = kept
            if skipped:
                print(f"\n({skipped} previously-rejected file(s) in {watch_dir} skipped - use --include-rejected to review them again)")

        plan = planner.build_plan(
            records,
            watch_dir,
            classifier,
            config.taxonomy,
            build_threshold,
            max_workers=config.classifier_max_concurrency,
            on_progress=_print_progress if records else None,
        )
        if records:
            print()  # end the \r progress line before any further output

        if plan.failures:
            print(f"\n{len(plan.failures)} file(s) failed to classify due to an error (they'll be retried next run):")
            for name, reason in plan.failures:
                print(f"  {name}: {reason}")

        if not plan.proposals:
            continue
        any_proposals = True

        print(f"\n=== {watch_dir} ===")
        aborted = False
        try:
            review_plan(plan, watch_dir, config.confidence_threshold, config.taxonomy, correction_log, dismissal_log)
        except ReviewAborted:
            aborted = True

        failures = executor.execute(plan, journal)
        approved_count = sum(1 for p in plan.proposals if p.approved) - len(failures)
        print(f"moved {approved_count} file(s) in {watch_dir} (batch {plan.batch_id})")
        for proposal, error in failures:
            print(f"  skipped {proposal.source.name}: {error}")

        if aborted:
            print("stopped early at your request.")
            break

    if not any_proposals:
        print("nothing to organize - no files matched your taxonomy above the confidence threshold")


@app.command()
def undo(
    batch_id: str = typer.Option(None, "--batch", help="Undo a specific batch id instead of the last run"),
    list_batches: bool = typer.Option(
        False, "--list", help="List recent batches (id, when, file count) instead of undoing anything"
    ),
) -> None:
    """Undo the last run, or a specific batch id."""
    journal = Journal(_DEFAULT_JOURNAL_PATH)

    if list_batches:
        _print_batches(journal)
        return

    try:
        if batch_id:
            undo_batch(journal, batch_id)
        else:
            undo_last(journal)
    except UndoFailed as e:
        typer.echo(f"undo failed: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo("undone.")


def _print_batches(journal: Journal) -> None:
    batches = journal.list_batches()
    if not batches:
        typer.echo("no batches recorded yet.")
        return
    for b in batches:
        if b.reverted_count == 0:
            status = "active"
        elif b.reverted_count == b.file_count:
            status = "fully reverted"
        else:
            status = f"{b.reverted_count}/{b.file_count} reverted"
        when = b.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        typer.echo(f"{b.batch_id}  {when}  {b.file_count} file(s)  [{status}]")


_CORRECTION_SNIPPET_PREVIEW_CHARS = 80


@app.command()
def corrections() -> None:
    """Show patterns in past [e]dit category corrections you've made during
    review - purely informational, never fed back into classification
    automatically. A repeated pair is a signal your taxonomy hint for one
    or both categories may need tightening."""
    log = CorrectionLog(_DEFAULT_CORRECTIONS_PATH)
    pairs = log.summarize()
    if not pairs:
        typer.echo("no corrections recorded yet.")
        return
    for (original, corrected), count, snippet in pairs:
        typer.echo(f"{original} -> {corrected}: {count} time(s)")
        if snippet:
            typer.echo(f'  e.g. "{_preview(snippet)}"')


@app.command()
def web(
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
    host: str = typer.Option("127.0.0.1", "--host", help="Interface to bind to"),
    port: int = typer.Option(8420, "--port", help="Port to listen on"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Don't automatically open a browser tab"),
) -> None:
    """Start the local web GUI - same core, a browser-based review flow
    instead of the terminal loop."""
    import webbrowser
    from threading import Timer

    import uvicorn

    from siftr.interfaces.web import create_app

    fastapi_app = create_app(config_path)
    url = f"http://{host}:{port}"
    if not no_browser:
        Timer(1.0, lambda: webbrowser.open(url)).start()
    typer.echo(f"siftr web running at {url} (Ctrl+C to stop)")
    uvicorn.run(fastapi_app, host=host, port=port, log_level="warning")


def _preview(snippet: str) -> str:
    flattened = " ".join(snippet.split())  # collapse newlines/whitespace to one line
    if len(flattened) > _CORRECTION_SNIPPET_PREVIEW_CHARS:
        return flattened[:_CORRECTION_SNIPPET_PREVIEW_CHARS].rstrip() + "..."
    return flattened


@taxonomy_app.command("list")
def taxonomy_list(
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
) -> None:
    """List every configured taxonomy category and its hint."""
    config = load_config(config_path)
    for category, hint in config.taxonomy.items():
        typer.echo(category)
        typer.echo(f"  {hint}")


@taxonomy_app.command("add")
def taxonomy_add(
    category: str = typer.Argument(..., help="New category, e.g. 'Documents/Contracts'"),
    hint: str = typer.Argument(..., help="Description the classifier uses to match files to this category"),
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
) -> None:
    """Add a new taxonomy category."""
    try:
        target = add_category(category, hint, config_path)
    except ConfigError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"added {category!r} to {target}")


@taxonomy_app.command("edit")
def taxonomy_edit(
    category: str = typer.Argument(..., help="Existing category to update"),
    hint: str = typer.Argument(..., help="New hint text, replacing the old one"),
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
) -> None:
    """Edit an existing taxonomy category's hint."""
    try:
        target = edit_category(category, hint, config_path)
    except ConfigError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"updated {category!r} in {target}")


@taxonomy_app.command("remove")
def taxonomy_remove(
    category: str = typer.Argument(..., help="Category to remove"),
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
) -> None:
    """Remove a taxonomy category."""
    try:
        target = remove_category(category, config_path)
    except ConfigError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"removed {category!r} from {target}")


@taxonomy_app.command("test")
def taxonomy_test(
    file: Path = typer.Argument(..., exists=True, dir_okay=False, help="File to classify against the current taxonomy"),
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
) -> None:
    """Classify one file against the current taxonomy and print the result -
    doesn't move anything or write to any cache/journal. For quickly
    checking whether a hint edit actually changes a file's classification,
    without running a full `siftr run` over the whole watch dir."""
    config = load_config(config_path)
    classifier = _build_classifier(config)
    try:
        classifier.check_ready()
    except ClassifierUnavailable as e:
        typer.echo(f"cannot start: {e}", err=True)
        raise typer.Exit(code=1)

    record = enrich(scanner.build_record(file.expanduser().resolve()))
    suggestion = classifier.classify(record, config.taxonomy)

    typer.echo(f"category: {suggestion.category}")
    typer.echo(f"confidence: {suggestion.confidence:.0%}")
    typer.echo(f"reason: {suggestion.reason}")
    if suggestion.suggested_filename:
        typer.echo(f"suggested filename: {suggestion.suggested_filename}")


@rules_app.command("list")
def rules_list(
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
) -> None:
    """List every configured custom filename rule, in match order."""
    config = load_config(config_path)
    if not config.custom_rules:
        typer.echo("no custom rules configured.")
        return
    for pattern, category in config.custom_rules:
        typer.echo(f"{pattern} -> {category}")


@rules_app.command("add")
def rules_add(
    pattern: str = typer.Argument(..., help="Filename glob, e.g. '*.ics' (same syntax as ignore_patterns)"),
    category: str = typer.Argument(..., help="Taxonomy category a matching file should go to"),
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
) -> None:
    """Add a new custom filename rule - a matching file skips the LLM entirely."""
    try:
        target = add_rule(pattern, category, config_path)
    except ConfigError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"added rule {pattern!r} -> {category!r} to {target}")


@rules_app.command("edit")
def rules_edit(
    pattern: str = typer.Argument(..., help="Existing rule's pattern to update"),
    category: str = typer.Argument(..., help="New category for this pattern"),
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
) -> None:
    """Change the category an existing custom rule points to."""
    try:
        target = edit_rule(pattern, category, config_path)
    except ConfigError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"updated rule {pattern!r} -> {category!r} in {target}")


@rules_app.command("remove")
def rules_remove(
    pattern: str = typer.Argument(..., help="Rule pattern to remove"),
    config_path: Path = typer.Option(None, "--config", help="Path to a config YAML file"),
) -> None:
    """Remove a custom filename rule."""
    try:
        target = remove_rule(pattern, config_path)
    except ConfigError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"removed rule {pattern!r} from {target}")


def _build_fast_classifier(config: Config) -> Classifier:
    fast: Classifier = RuleBasedClassifier()
    if config.custom_rules:
        # User rules always win over the hardcoded extension rules - if you
        # bothered to configure one, it should never lose to a generic
        # built-in guess.
        fast = HybridClassifier(CustomRuleClassifier(config.custom_rules), fast)
    return fast


def _build_classifier(config: Config) -> Classifier:
    if config.classifier_backend == "ollama":
        inner = OllamaClassifier(
            config.classifier_model,
            timeout_seconds=config.classifier_timeout_seconds,
            vision_model=config.classifier_vision_model,
            suggest_filenames_text=config.classifier_suggest_filenames_text,
            suggest_filenames_vision=config.classifier_suggest_filenames_vision,
            flag_handwriting=config.classifier_flag_handwriting,
        )
        cache = ClassificationCache(_DEFAULT_CACHE_PATH)
        cached = CachingClassifier(
            inner,
            cache,
            config.classifier_model,
            config.classifier_vision_model,
            config.classifier_suggest_filenames_text,
            config.classifier_suggest_filenames_vision,
            config.classifier_flag_handwriting,
        )
        fast = _build_fast_classifier(config)
        if config.classifier_vision_model:
            vision_model = config.classifier_vision_model
            fast = DeferringClassifier(fast, lambda record: wants_vision_classification(record, vision_model))
        fast = DeferringClassifier(fast, wants_content_aware_classification)
        return HybridClassifier(fast, cached)
    return _build_fast_classifier(config)


if __name__ == "__main__":
    app()
