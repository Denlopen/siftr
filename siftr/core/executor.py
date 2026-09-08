"""Perform only the approved moves in a Plan, journaling every action.

The only module allowed to touch the filesystem's write path.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from datetime import datetime

from siftr.models import ActionLogEntry, Plan, Proposal
from siftr.storage.journal import Journal


class ExecutionFailed(Exception):
    """Base for a failure that costs exactly one proposal.

    Every subclass is caught per-proposal by execute() and handed back to
    the caller to report - never raised out of a batch. The other
    proposals in the same plan were independently approved by the user and
    are still safe to act on, so one of them failing must never decide
    their fate too.
    """


class DestinationExists(ExecutionFailed):
    """Raised when a destination that was free at plan time is occupied now."""


class MoveFailed(ExecutionFailed):
    """Raised when the move itself fails at the filesystem level - no
    permission on the destination directory, a cross-device rename, a full
    disk, a read-only mount. Wraps the underlying OSError.

    Its own class (rather than letting the OSError propagate) exists
    because it used to propagate: a single unwritable destination aborted
    the whole loop and silently abandoned every remaining approved
    proposal, which is exactly what execute()'s contract promises not to
    do for a collision.
    """


@dataclass
class ExecutionReport:
    """What execute() actually did, as opposed to what it was asked to do.

    The two differ more often than you'd think, which is why callers get
    this instead of deriving a count from the plan: an approved proposal
    whose source vanished between approval and execution is skipped
    silently and on purpose (the world changed; that's not an error), so
    "number approved minus number failed" - what both interfaces used to
    print - quietly counted those as moved.
    """

    moved: list[Proposal] = field(default_factory=list)
    failures: list[tuple[Proposal, ExecutionFailed]] = field(default_factory=list)


def execute(plan: Plan, journal: Journal) -> ExecutionReport:
    """Perform every approved move, journaling each one.

    A single failure - a destination collision (DestinationExists) or the
    move itself failing (MoveFailed) - skips just that proposal and is
    collected into the returned report for the caller to relay. It must not
    abort the rest of an already-approved batch, since the other proposals
    were independently approved by the user and are still safe to act on.
    """
    report = ExecutionReport()
    for proposal in plan.proposals:
        if not proposal.approved:
            continue  # None (undecided) or False (rejected) - never touched
        try:
            if _execute_one(proposal, plan.batch_id, journal):
                report.moved.append(proposal)
        except ExecutionFailed as e:
            report.failures.append((proposal, e))
    return report


def _execute_one(proposal: Proposal, batch_id: str, journal: Journal) -> bool:
    """True if the file actually moved. False means it was skipped for a
    reason that isn't a failure - see the vanished-source case below."""
    source = proposal.source
    destination = proposal.final_destination

    if not source.exists():
        # Approved a while ago, gone now (user deleted it, something else
        # moved it) - nothing to move, so nothing to journal. The world
        # changed since planning; that's not an error condition.
        return False

    if destination.exists():
        # planner.py already avoided this destination at plan-build time,
        # but the user may have taken minutes to approve - re-check right
        # before acting instead of trusting a now-possibly-stale plan.
        # Never silently overwrite.
        raise DestinationExists(f"{destination} already exists - refusing to overwrite it")

    # Journal BEFORE moving, not after: if the process dies mid-move, a
    # journal entry with no matching move is safely detectable later
    # (source still exists, destination doesn't) and can just be skipped -
    # whereas a move that actually happened with *no* journal entry is
    # unrecoverable and breaks the "every move is reversible" guarantee
    # this whole tool is built on.
    journal.append(
        ActionLogEntry(
            source=source,
            destination=destination,
            timestamp=datetime.now(),
            batch_id=batch_id,
        )
    )

    try:
        # Both steps are part of "perform the move" and both fail for the
        # same everyday reasons (an unwritable destination directory, a
        # full disk, a read-only mount), so both belong inside the guard -
        # mkdir failing used to abort the batch just as surely as move did.
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    except OSError as e:
        # The journal entry above is now a phantom (recorded, never
        # performed). That's the safe direction of the two, and undo.py
        # already handles it: _revert_one() sees the destination missing
        # and the source still present, and returns without touching
        # anything. Report the failure and let the caller carry on with
        # the rest of the batch.
        raise MoveFailed(f"could not move {source} to {destination}: {e}") from e

    return True
