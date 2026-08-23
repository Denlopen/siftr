"""Perform only the approved moves in a Plan, journaling every action.

The only module allowed to touch the filesystem's write path.
"""

from __future__ import annotations

import shutil
from datetime import datetime

from siftr.models import ActionLogEntry, Plan, Proposal
from siftr.storage.journal import Journal


class DestinationExists(Exception):
    """Raised when a destination that was free at plan time is occupied now."""


def execute(plan: Plan, journal: Journal) -> list[tuple[Proposal, DestinationExists]]:
    """Perform every approved move, journaling each one.

    A single destination collision (see DestinationExists) skips just that
    proposal and is collected into the returned list for the caller to
    report - it must not abort the rest of an already-approved batch, since
    the other proposals were independently approved by the user and are
    still safe to act on.
    """
    failures: list[tuple[Proposal, DestinationExists]] = []
    for proposal in plan.proposals:
        if not proposal.approved:
            continue  # None (undecided) or False (rejected) - never touched
        try:
            _execute_one(proposal, plan.batch_id, journal)
        except DestinationExists as e:
            failures.append((proposal, e))
    return failures


def _execute_one(proposal: Proposal, batch_id: str, journal: Journal) -> None:
    source = proposal.source
    destination = proposal.final_destination

    if not source.exists():
        # Approved a while ago, gone now (user deleted it, something else
        # moved it) - nothing to move, so nothing to journal. The world
        # changed since planning; that's not an error condition.
        return

    if destination.exists():
        # planner.py already avoided this destination at plan-build time,
        # but the user may have taken minutes to approve - re-check right
        # before acting instead of trusting a now-possibly-stale plan.
        # Never silently overwrite.
        raise DestinationExists(f"{destination} already exists - refusing to overwrite it")

    destination.parent.mkdir(parents=True, exist_ok=True)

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

    shutil.move(str(source), str(destination))
