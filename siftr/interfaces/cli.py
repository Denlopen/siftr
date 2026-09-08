"""Interactive terminal approval loop. Talks to core only via Plan/Proposal.

review_plan() mutates each Proposal's .approved / .edited_destination in
place, then run() hands the same Plan to executor.execute(). Nothing in
this module ever calls a move directly - that stays executor.py's job.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import typer

from siftr.config import (
    ConfigError,
    add_category,
    add_rule,
    edit_category,
    edit_rule,
    load_config,
    remove_category,
    remove_rule,
)
from siftr.core import scanner
from siftr.core.classifier import ClassifierUnavailable, HANDWRITING_REVIEW_CATEGORY
from siftr.core.extractor import enrich
from siftr.core.undo import UndoFailed
from siftr.models import Plan, Proposal
from siftr.session import Session, StoragePaths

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


def _storage_paths() -> StoragePaths:
    # Read at call time, not import time, so the _DEFAULT_* constants above
    # stay monkeypatchable the way this module's tests already rely on.
    return StoragePaths(
        journal=_DEFAULT_JOURNAL_PATH,
        classification_cache=_DEFAULT_CACHE_PATH,
        extraction_cache=_DEFAULT_EXTRACTION_CACHE_PATH,
        corrections=_DEFAULT_CORRECTIONS_PATH,
        dismissals=_DEFAULT_DISMISSALS_PATH,
    )


class ReviewAborted(Exception):
    """Raised on [q]uit. Decisions made before quitting are still honored -
    run() executes whatever was already approved, then stops early."""


def review_plan(
    plan: Plan,
    watch_dir: Path,
    confidence_threshold: float,
    taxonomy: dict[str, str] | None = None,
    session: Session | None = None,
) -> None:
    approve_all_remaining = False
    left_for_you: list[Proposal] = []

    for index, proposal in enumerate(plan.proposals, start=1):
        if approve_all_remaining:
            if _needs_your_eyes(proposal, confidence_threshold):
                # [a]ll remaining means "the routine ones are fine" - it
                # shouldn't quietly sweep in the two kinds of proposal this
                # tool otherwise goes out of its way to make you look at: a
                # guess below your own confidence threshold (visible only
                # via --show-all in the first place) and a file the vision
                # model flagged as handwriting, which is routed for review
                # precisely because its category guess isn't trusted.
                left_for_you.append(proposal)
                continue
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
                if session is not None:
                    session.record_dismissal(proposal)
                break
            if choice in ("e", "edit"):
                _edit_destination(proposal, watch_dir)
                proposal.approved = True
                if session is not None:
                    session.record_correction(proposal, watch_dir)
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

    if left_for_you:
        print(f"\n{len(left_for_you)} proposal(s) were left undecided rather than approved in bulk:")
        for proposal in left_for_you:
            why = (
                "flagged for review (handwriting)"
                if proposal.category == HANDWRITING_REVIEW_CATEGORY
                else f"low confidence ({proposal.confidence:.0%})"
            )
            print(f"  {proposal.source.name}: {why}")
        print("re-run to decide on them individually.")


def _needs_your_eyes(proposal: Proposal, confidence_threshold: float) -> bool:
    return (
        proposal.confidence < confidence_threshold
        or proposal.category == HANDWRITING_REVIEW_CATEGORY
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
    session = Session(config, _storage_paths())
    try:
        session.check_ready()
    except ClassifierUnavailable as e:
        typer.echo(f"cannot start: {e}", err=True)
        raise typer.Exit(code=1)

    any_proposals = False

    # Iterated lazily: quitting after the first watch dir must not have
    # already spent LLM time classifying the ones you never looked at.
    for result in session.scan(show_all=show_all, include_rejected=include_rejected, on_progress=_print_progress):
        if result.error:
            typer.echo(f"\nskipping {result.watch_dir}: {result.error}", err=True)
            continue

        watch_dir, plan = result.watch_dir, result.plan
        if result.skipped_rejected:
            print(
                f"\n({result.skipped_rejected} previously-rejected file(s) in {watch_dir} skipped"
                " - use --include-rejected to review them again)"
            )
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
            review_plan(plan, watch_dir, config.confidence_threshold, config.taxonomy, session)
        except ReviewAborted:
            aborted = True

        report = session.execute(plan)
        print(f"moved {len(report.moved)} file(s) in {watch_dir} (batch {plan.batch_id})")
        for proposal, error in report.failures:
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
    session = Session(paths=_storage_paths())

    if list_batches:
        _print_batches(session)
        return

    try:
        session.undo(batch_id)
    except UndoFailed as e:
        typer.echo(f"undo failed: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo("undone.")


def _print_batches(session: Session) -> None:
    batches = session.batches()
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
    pairs = Session(paths=_storage_paths()).corrections_summary()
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
    session = Session(config, _storage_paths())
    try:
        session.check_ready()
    except ClassifierUnavailable as e:
        typer.echo(f"cannot start: {e}", err=True)
        raise typer.Exit(code=1)

    record = enrich(scanner.build_record(file.expanduser().resolve()))
    suggestion = session.classifier.classify(record, config.taxonomy)

    typer.echo(f"category: {suggestion.category}")
    # Which strategy answered, not just what it said. A surprising result
    # is usually a routing surprise - a custom rule that didn't fire, an
    # image that went to the text model - and that used to be invisible.
    typer.echo(f"decided by: {suggestion.route or 'nothing matched'}")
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


if __name__ == "__main__":
    app()
