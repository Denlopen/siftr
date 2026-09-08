"""Turn raw classifier Suggestions into a reviewable Plan of Proposals.

Responsible for the parts that must never be left to the model: refusing
any destination that would resolve outside watch_dir (critical now that a
destination can originate from an LLM's output), resolving destination
collisions, and dropping suggestions below the configured confidence
threshold.
"""

from __future__ import annotations

import difflib
import itertools
import uuid
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from siftr.core.classifier import Classifier, Suggestion
from siftr.models import FileRecord, Plan, Proposal

# classify() calls are I/O-bound (waiting on Ollama's HTTP response), so
# threads genuinely overlap them despite the GIL - no need for asyncio.
#
# Low on purpose. Ollama serves one local model, so concurrent requests
# queue rather than parallelise, and the wait counts against each file's
# own timeout: measured directly with four 8B classifications in flight,
# one of them hit the 180s timeout and failed for no reason but
# contention. Raising this makes runs fail sooner, not finish faster,
# unless you're genuinely serving several models at once.
_DEFAULT_MAX_WORKERS = 2

# Below this, a content_snippet is too short/generic (e.g. a single line)
# for a similarity ratio to mean anything - short snippets can coincidentally
# share a lot of common words without being the same document at all.
_MIN_SNIPPET_LENGTH_FOR_DUPLICATE_CHECK = 200

# Chosen conservatively from observation, not derived: two genuinely
# unrelated documents in the same category rarely cross this; two drafts of
# the same report (shared title page, author list, boilerplate) comfortably
# clear it. Tune if it proves too noisy or too quiet in practice.
_DUPLICATE_SIMILARITY_THRESHOLD = 0.6


class UnsafeDestination(Exception):
    """Raised when a suggested destination would resolve outside watch_dir."""


def build_plan(
    records: list[FileRecord],
    watch_dir: Path,
    classifier: Classifier,
    taxonomy: dict[str, str],
    confidence_threshold: float,
    max_workers: int = _DEFAULT_MAX_WORKERS,
    on_progress: Callable[[int, int], None] | None = None,
) -> Plan:
    watch_dir = watch_dir.expanduser().resolve()
    plan = Plan(batch_id=str(uuid.uuid4()), created_at=datetime.now())
    taken_destinations: set[Path] = set()

    # Classification is independent per file, so it can run concurrently.
    # The dedup/collision-resolution loop below it is not (taken_destinations
    # depends on processing order), so only this step is parallel.
    suggestions = _classify_all(records, classifier, taxonomy, max_workers, on_progress)
    already_organized = _find_already_organized(records, suggestions, watch_dir)
    suggestions = _disambiguate_collisions(records, suggestions, watch_dir, classifier, already_organized)
    duplicate_notes = _find_duplicate_notes(records, suggestions, already_organized)
    sources_leaving = _sources_leaving(records, suggestions, already_organized, confidence_threshold)

    for i, (record, suggestion) in enumerate(zip(records, suggestions)):
        if suggestion.failed:
            plan.failures.append((record.path.name, suggestion.reason))

        if not suggestion.destination_subpath:
            continue  # e.g. RuleBasedClassifier's "Unsorted" - no real suggestion to propose

        if suggestion.confidence < confidence_threshold:
            continue

        try:
            candidate = _candidate_destination(watch_dir, suggestion.destination_subpath)
        except UnsafeDestination as e:
            # A single escaping subpath used to abort the whole plan. It's
            # exactly the case this module exists to catch, so refusing it
            # is right - refusing every *other* file alongside it isn't.
            plan.failures.append((record.path.name, str(e)))
            continue

        if candidate == record.path.resolve():
            continue  # already exactly where it belongs - nothing to propose

        destination = _dedupe(candidate, taken_destinations, sources_leaving)
        taken_destinations.add(destination)

        plan.proposals.append(
            Proposal(
                source=record.path,
                destination=destination,
                category=suggestion.category,
                reason=suggestion.reason,
                confidence=suggestion.confidence,
                duplicate_note=duplicate_notes.get(i),
                content_snippet=record.content_snippet,
            )
        )

    return plan


def _classify_all(
    records: list[FileRecord],
    classifier: Classifier,
    taxonomy: dict[str, str],
    max_workers: int,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[Suggestion]:
    total = len(records)

    if max_workers <= 1 or total <= 1:
        results = []
        for record in records:
            results.append(_safe_classify(classifier, record, taxonomy))
            if on_progress:
                on_progress(len(results), total)
        return results

    # as_completed() rather than executor.map() specifically so progress
    # reflects files as they *actually* finish, not submission order - a
    # slow first file would otherwise block map()'s iterator from yielding
    # anything, making progress look stalled even while later files (vision
    # calls are much slower than text ones) have already come back.
    results: list[Suggestion | None] = [None] * total
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(_safe_classify, classifier, record, taxonomy): i
            for i, record in enumerate(records)
        }
        for future in as_completed(future_to_index):
            results[future_to_index[future]] = future.result()
            completed += 1
            if on_progress:
                on_progress(completed, total)
    return results


def _safe_classify(classifier: Classifier, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
    """Classifier.classify is documented never to raise for an unrecognized
    file, but "documented" isn't "guaranteed" - a cache write hitting a
    full disk, or a bug in any of the six classifier wrappers, lands here
    instead. Without this the exception escapes as_completed() and destroys
    the entire batch, so one unlucky file costs every other file's work
    too. Reported the same way a genuine backend failure is: failed=True,
    which planner surfaces in Plan.failures for the user to see.
    """
    try:
        return classifier.classify(record, taxonomy)
    except Exception as e:
        return Suggestion(
            category="Unsorted",
            destination_subpath="",
            confidence=0.0,
            reason=f"classifier raised {type(e).__name__}: {e}",
            failed=True,
        )


def _sources_leaving(
    records: list[FileRecord],
    suggestions: list[Suggestion],
    already_organized: set[int],
    confidence_threshold: float,
) -> set[Path]:
    """Paths that won't be occupied by the end of this batch, because the
    file sitting there is itself being proposed for a move.

    Lets _dedupe hand a later file the slot an earlier one is vacating
    instead of pushing it to "name (1)" over ground that's about to be
    free. Mirrors build_plan's own conditions for turning a suggestion into
    a proposal - a file that's below the threshold, has no suggestion, or
    is already exactly where it belongs is *staying*, and offering its
    location to something else would propose writing over a file nobody
    asked to move.

    Still only a planning-time nicety either way: executor.py re-checks the
    destination immediately before every move, so a vacancy that doesn't
    happen (the occupant's move rejected during review, or failed) is
    caught there and reported rather than overwriting anything.
    """
    return {
        records[i].path.resolve()
        for i, suggestion in enumerate(suggestions)
        if suggestion.destination_subpath
        and suggestion.confidence >= confidence_threshold
        and i not in already_organized
    }


def _find_already_organized(records: list[FileRecord], suggestions: list[Suggestion], watch_dir: Path) -> set[int]:
    """Indices of records whose suggestion resolves to exactly where the
    file already is - a stable, previously-organized file with nothing new
    to say about it this run. Computed once and reused by both collision
    disambiguation (never touch an already-correct file just because
    something new happens to collide with it - see _disambiguate_collisions)
    and duplicate detection (never worth re-comparing two files that were
    both already stable and unchanged as of the last run - see
    _find_duplicate_notes), instead of three separate re-derivations of the
    same "is this where it already lives" fact."""
    already_organized: set[int] = set()
    for i, suggestion in enumerate(suggestions):
        if not suggestion.destination_subpath or suggestion.confidence <= 0.0:
            continue
        try:
            candidate = _candidate_destination(watch_dir, suggestion.destination_subpath)
        except UnsafeDestination:
            continue  # can't be "already where it belongs" - build_plan reports it
        if candidate == records[i].path.resolve():
            already_organized.add(i)
    return already_organized


def _candidate_destination(watch_dir: Path, destination_subpath: str) -> Path:
    # .resolve() collapses any ".." in destination_subpath (and follows any
    # symlink already sitting in watch_dir) before we check the boundary -
    # checking the raw, unresolved path would miss both.
    candidate = (watch_dir / destination_subpath).resolve()

    if watch_dir not in candidate.parents:
        raise UnsafeDestination(f"refusing to propose {candidate} - it resolves outside {watch_dir}")

    return candidate


def _disambiguate_collisions(
    records: list[FileRecord],
    suggestions: list[Suggestion],
    watch_dir: Path,
    classifier: Classifier,
    already_organized: set[int],
) -> list[Suggestion]:
    """Before the generic "(1)" suffix in _dedupe() ever kicks in, give the
    classifier one chance to name two same-destination files so their
    difference is clear (e.g. a draft vs a final report sharing a
    boilerplate title page) instead of a meaningless numeric suffix.

    Scoped tightly to exact two-way collisions on the *proposed* destination
    - three-or-more-way collisions are rare and not worth the extra
    complexity of a group negotiation, and they still fall back to the
    ordinary suffix behavior below. Classifiers that don't override
    disambiguate_filenames (RuleBasedClassifier, and OllamaClassifier with
    suggest_filenames_text off) always return (None, None), so this is a
    no-op and behavior is unchanged unless a backend actually offers an
    opinion.
    """
    by_candidate: dict[Path, list[int]] = defaultdict(list)
    for i, suggestion in enumerate(suggestions):
        if not suggestion.destination_subpath or suggestion.confidence <= 0.0:
            continue
        if i in already_organized:
            # Already exactly where it belongs - never a disambiguation
            # candidate, even if something else happens to collide with it.
            # Mutating this suggestion's destination_subpath here would make
            # the "already there, nothing to propose" check in build_plan()
            # miss it, silently turning a stable, already-organized file into
            # an unwanted rename+move proposal it never asked for.
            continue
        try:
            candidate = _candidate_destination(watch_dir, suggestion.destination_subpath)
        except UnsafeDestination:
            continue  # never a disambiguation candidate - build_plan reports it
        by_candidate[candidate].append(i)

    updated = list(suggestions)
    for indices in by_candidate.values():
        if len(indices) != 2:
            continue  # 1 = no collision; 3+ left to the plain suffix fallback
        a, b = indices
        if not _looks_like_the_same_document(records[a], records[b]):
            # Two files that just happen to share a filename and category
            # aren't necessarily related versions of the same document - the
            # plain "(1)" suffix _dedupe() falls back to is more honest than
            # an LLM inventing a distinguishing name for two unrelated files.
            continue
        name_a, name_b = classifier.disambiguate_filenames(records[a], records[b])
        if not name_a or not name_b or name_a == name_b:
            continue
        updated[a] = _renamed(updated[a], records[a], name_a)
        updated[b] = _renamed(updated[b], records[b], name_b)

    return updated


def _renamed(suggestion: Suggestion, record: FileRecord, filename: str) -> Suggestion:
    return replace(
        suggestion,
        destination_subpath=f"{suggestion.category}/{filename}{record.extension}",
        suggested_filename=filename,
    )


def _find_duplicate_notes(
    records: list[FileRecord], suggestions: list[Suggestion], already_organized: set[int]
) -> dict[int, str]:
    """Best-effort "this might be the same document as X" heads-up, purely
    informational - it never changes a category or destination on its own,
    the same way flag_handwriting defers to the user instead of guessing.

    Compares each record's already-extracted content_snippet (capped at
    SNIPPET_MAX_CHARS, not the full file - no extra I/O beyond what
    extraction already did) against others proposed for the *same* category,
    using difflib's dependency-free SequenceMatcher.ratio() as a cheap
    similarity heuristic. Scoped to same-category pairs both to keep the
    comparison cheap on a large batch and because two genuinely unrelated
    files are rarely proposed for the same folder anyway.

    A pair where *both* sides are already_organized (stable, unchanged since
    the last run) is never compared at all - their content hasn't changed,
    so their similarity hasn't either, and re-running difflib over every
    old-vs-old pair in a category on every single run would make this whole
    check grow quadratically with the size of your organized archive for
    zero new information. Only pairs involving at least one file that's new
    this run (new-vs-new, new-vs-old) are worth the comparison.

    Never tries to decide which copy is "the real one" - a file's mtime is
    an authoring-time proxy at best (a re-download or sync can reorder it
    for reasons that have nothing to do with which draft is newer), so this
    only ever names the relative date difference and leaves the decision to
    a human.
    """
    eligible = [
        i
        for i, (record, suggestion) in enumerate(zip(records, suggestions))
        if suggestion.confidence > 0.0
        and record.content_snippet
        and len(record.content_snippet) >= _MIN_SNIPPET_LENGTH_FOR_DUPLICATE_CHECK
    ]

    by_category: dict[str, list[int]] = defaultdict(list)
    for i in eligible:
        by_category[suggestions[i].category].append(i)

    notes: dict[int, str] = {}
    for indices in by_category.values():
        new_indices = [i for i in indices if i not in already_organized]
        old_indices = [i for i in indices if i in already_organized]
        pairs = itertools.chain(
            itertools.combinations(new_indices, 2),
            itertools.product(new_indices, old_indices),
        )
        for a, b in pairs:
            if a in notes and b in notes:
                continue  # both already flagged against some other match
            if not _looks_like_the_same_document(records[a], records[b]):
                continue
            notes.setdefault(a, _duplicate_note(records[a], records[b]))
            notes.setdefault(b, _duplicate_note(records[b], records[a]))

    return notes


def _looks_like_the_same_document(record_a: FileRecord, record_b: FileRecord) -> bool:
    """Shared by duplicate detection and collision disambiguation: both need
    to know whether two files are plausibly different versions of the same
    document (a draft vs a final, this year's vs last year's) rather than
    two unrelated files that just happen to land in the same category or
    share a filename. A short or missing snippet can't say anything
    meaningful about similarity, so it's treated as "no, don't know" rather
    than a false yes."""
    a, b = record_a.content_snippet, record_b.content_snippet
    if not a or not b:
        return False
    if len(a) < _MIN_SNIPPET_LENGTH_FOR_DUPLICATE_CHECK or len(b) < _MIN_SNIPPET_LENGTH_FOR_DUPLICATE_CHECK:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= _DUPLICATE_SIMILARITY_THRESHOLD


def _duplicate_note(this_record: FileRecord, other_record: FileRecord) -> str:
    if this_record.modified_at < other_record.modified_at:
        relation = "this one is older"
    elif this_record.modified_at > other_record.modified_at:
        relation = "this one is newer"
    else:
        relation = "same modified time"
    return f"possible duplicate of {other_record.path.name!r} - {relation}, you decide which to keep"


def _dedupe(candidate: Path, taken: set[Path], sources_leaving: set[Path] = frozenset()) -> Path:
    # Checked against both this plan's other proposals (taken) and the real
    # filesystem (.exists()) so two files never get proposed to the same
    # spot, and we never plan to silently overwrite something already
    # there. This is a planning-time nicety, not a guarantee - time passes
    # between a user approving a plan and executor.py running it, so
    # executor.py must re-check immediately before every move regardless.
    def _free(path: Path) -> bool:
        if path in taken:
            return False
        return not path.exists() or path in sources_leaving

    if _free(candidate):
        return candidate

    stem, suffix, parent = candidate.stem, candidate.suffix, candidate.parent
    attempt = 1
    while True:
        alternative = parent / f"{stem} ({attempt}){suffix}"
        if _free(alternative):
            return alternative
        attempt += 1
