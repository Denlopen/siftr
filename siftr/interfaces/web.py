"""Local web GUI - talks to core only via Plan/Proposal, same contract
cli.py follows. The only two things that differ from cli.py's run() are (1)
review happens one HTTP request at a time instead of one blocking terminal
loop, and (2) the current Plan(s) live in memory for the server process's
lifetime instead of a single function call - this is a single-user local
tool, not a multi-tenant service, so one in-memory state object per server
process is the right level of complexity, not a database.

Deliberately does not import anything from interfaces/cli.py (and vice
versa) - each interface should depend only on the layers beneath it, never
on the other interface, so neither can develop a hidden coupling to the
other's internals.

That principle used to be served by duplicating cli.py's classifier
composition and decision logging here, which kept costing us: the same fix
had to land twice, correctly, in parallel, and once didn't. The duplicates
are gone - both interfaces now drive siftr/session.py, which is underneath
both of them rather than beside either.
"""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# A plain cross-origin HTML form (or a `no-cors` fetch) submitted from some
# unrelated webpage can never set a custom header - only same-origin JS can
# (a cross-origin script setting one would trigger a CORS preflight this
# server never grants). That's the entire CSRF defense below: no session,
# no login, no token - just "did this request's own JS actually choose to
# identify itself," which a blind cross-origin form submission structurally
# cannot do. Verified directly before this existed: /api/execute and
# /api/undo both fully processed a request with no body and no special
# headers at all - exactly what an unrelated malicious webpage's auto-
# submitting form could send while `siftr web` happens to be running in the
# same browser. Binding to 127.0.0.1 (the default) only blocks a remote
# attacker; it does nothing against the user's own browser being the vector.
_CLIENT_HEADER = "x-siftr-client"
_STATE_CHANGING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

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
from siftr.core.classifier import ClassifierUnavailable, HANDWRITING_REVIEW_CATEGORY
from siftr.core.undo import UndoFailed
from siftr.models import Plan, Proposal
from siftr.session import DirectoryResult, Session, StoragePaths

_DEFAULT_JOURNAL_PATH = Path("~/.config/siftr/journal.jsonl").expanduser()
_DEFAULT_CACHE_PATH = Path("~/.config/siftr/classify_cache.jsonl").expanduser()
_DEFAULT_EXTRACTION_CACHE_PATH = Path("~/.config/siftr/extraction_cache.jsonl").expanduser()
_DEFAULT_CORRECTIONS_PATH = Path("~/.config/siftr/corrections.jsonl").expanduser()
_DEFAULT_DISMISSALS_PATH = Path("~/.config/siftr/dismissed.jsonl").expanduser()

_STATIC_DIR = Path(__file__).resolve().parent / "web_static"


class _State:
    """Everything held in memory between requests. One instance per running
    server (see create_app) - never a module-level singleton, so tests (and
    a future multi-instance use) get fully independent state.

    proposals is keyed by an id that counts up forever across the server's
    whole lifetime, never reset to 0 on a fresh /api/run - two browser tabs
    (or one tab that just hasn't refreshed) holding ids from a run that's
    since been replaced must get a clean 404 on the old id, never silently
    land on a same-numbered proposal from the new run instead.

    `lock` serializes the request handlers that read-then-write this state.
    FastAPI runs a plain `def` endpoint in a threadpool, so "one user, one
    browser" still means genuinely concurrent handlers: two /api/run calls
    could both pass the pending-proposals guard before either stored a
    plan, and a double-clicked Execute could run the same plan twice.
    Held across the whole of a scan, which can take minutes - that's
    intended, since executing a plan while a rescan is replacing it is
    exactly the interleaving worth refusing."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.plans: list[Plan] = []
        self.proposals: dict[int, Proposal] = {}
        self.proposal_watch_dir: dict[int, Path] = {}
        self.session: Session | None = None
        self.confidence_threshold = 0.0
        self._next_id = 0

    def load(
        self,
        planned: list[DirectoryResult],
        session: Session,
        confidence_threshold: float = 0.0,
    ) -> None:
        self.plans = [d.plan for d in planned]
        self.proposals = {}
        self.proposal_watch_dir = {}
        self.session = session
        # Always your configured threshold, never the (possibly zeroed)
        # one a show_all scan built with - it's what marks a proposal as
        # one you should look at rather than approve in bulk.
        self.confidence_threshold = confidence_threshold
        for directory in planned:
            watch_dir = directory.watch_dir
            for proposal in directory.plan.proposals:
                self.proposals[self._next_id] = proposal
                self.proposal_watch_dir[self._next_id] = watch_dir
                self._next_id += 1

    def clear(self) -> None:
        self.plans = []
        self.proposals = {}
        self.proposal_watch_dir = {}


class ProposalAction(BaseModel):
    action: str  # "approve" | "reject" | "edit"
    destination: str | None = None  # required when action == "edit"


class RunRequest(BaseModel):
    force: bool = False  # discard an existing unexecuted plan and rescan anyway
    show_all: bool = False  # also include suggestions below the confidence threshold
    include_rejected: bool = False  # also re-propose files previously rejected with reject


class UndoRequest(BaseModel):
    batch_id: str | None = None


class TaxonomyEntry(BaseModel):
    category: str
    hint: str


class HintUpdate(BaseModel):
    hint: str


class RuleEntry(BaseModel):
    pattern: str
    category: str


class RuleCategoryUpdate(BaseModel):
    category: str


def create_app(
    config_path: Path | None = None,
    journal_path: Path = _DEFAULT_JOURNAL_PATH,
    cache_path: Path = _DEFAULT_CACHE_PATH,
    extraction_cache_path: Path = _DEFAULT_EXTRACTION_CACHE_PATH,
    corrections_path: Path = _DEFAULT_CORRECTIONS_PATH,
    dismissals_path: Path = _DEFAULT_DISMISSALS_PATH,
) -> FastAPI:
    """Build a fresh FastAPI app with its own isolated in-memory state.
    Paths default to the real on-disk locations siftr always uses; tests
    override them to point at a tmp_path instead, the same way isolated
    CLI tests redirect cli.py's _DEFAULT_* constants."""
    app = FastAPI(title="siftr")
    state = _State()
    storage = StoragePaths(
        journal=journal_path,
        classification_cache=cache_path,
        extraction_cache=extraction_cache_path,
        corrections=corrections_path,
        dismissals=dismissals_path,
    )
    # Config-less on purpose: recording a decision, executing an approved
    # plan, and reading past runs all work on what siftr has already
    # written. Only scanning needs a loadable config, and /api/run builds
    # its own Session with one.
    decisions = Session(paths=storage)

    @app.middleware("http")
    async def _require_client_header(request: Request, call_next):
        if request.method in _STATE_CHANGING_METHODS and request.headers.get(_CLIENT_HEADER) != "1":
            return JSONResponse({"detail": "missing required client header"}, status_code=403)
        return await call_next(request)

    @app.post("/api/run")
    def run_scan(body: RunRequest = RunRequest()):
        with state.lock:
            if state.proposals and not body.force:
                # A second scan before the first plan's decisions were
                # executed would otherwise silently throw away everything
                # already approved/rejected/edited, with no way to get it
                # back - refuse by default, same as this whole project
                # refuses to discard a human decision without being asked.
                #
                # Guarded on the proposals, not on the plans: a scan that
                # finds nothing to organize still produces one (empty) plan
                # per watch dir, so guarding on those made every rescan
                # after an empty one refuse with "0 proposal(s) haven't
                # been executed yet" - nothing pending, nothing to protect,
                # and no way past it but to discard.
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"{len(state.proposals)} proposal(s) from a previous run haven't been executed yet - "
                        "execute or discard them first, or pass force=true to rescan and discard them."
                    ),
                )

            try:
                config = load_config(config_path)
            except ConfigError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

            session = Session(config, storage)
            try:
                session.check_ready()
            except ClassifierUnavailable as e:
                raise HTTPException(status_code=503, detail=str(e)) from e

            planned: list[DirectoryResult] = []
            directory_errors: list[str] = []
            skipped_rejected = 0
            for result in session.scan(show_all=body.show_all, include_rejected=body.include_rejected):
                if result.error:
                    directory_errors.append(result.error)
                    continue
                planned.append(result)
                skipped_rejected += result.skipped_rejected

            state.load(planned, session, config.confidence_threshold)
            return {
                "proposals": [
                    _proposal_json(i, p, state.confidence_threshold) for i, p in state.proposals.items()
                ],
                "failures": [
                    {"name": name, "reason": reason}
                    for d in planned for name, reason in d.plan.failures
                ],
                "directory_errors": directory_errors,
                "skipped_rejected": skipped_rejected,
            }

    @app.get("/api/proposals")
    def list_proposals():
        return {"proposals": [_proposal_json(i, p, state.confidence_threshold) for i, p in state.proposals.items()]}

    @app.get("/api/proposals/{proposal_id}/file")
    def get_proposal_file(proposal_id: int):
        # Serves the real file so the browser can open/render it directly -
        # never accepts a path from the client, only an id already resolved
        # to a real source path server-side during /api/run.
        proposal = state.proposals.get(proposal_id)
        if proposal is None:
            raise HTTPException(status_code=404, detail="no such proposal")
        if not proposal.source.exists():
            raise HTTPException(status_code=404, detail="source file no longer exists")
        return FileResponse(proposal.source)

    @app.post("/api/proposals/{proposal_id}")
    def update_proposal(proposal_id: int, body: ProposalAction):
        with state.lock:
            proposal = state.proposals.get(proposal_id)
            if proposal is None:
                raise HTTPException(status_code=404, detail="no such proposal")

            if body.action == "approve":
                proposal.approved = True
            elif body.action == "reject":
                proposal.approved = False
                decisions.record_dismissal(proposal)
            elif body.action == "edit":
                if not body.destination:
                    raise HTTPException(status_code=400, detail="destination is required for an edit")
                proposal.edited_destination = Path(body.destination)
                proposal.approved = True
                watch_dir = state.proposal_watch_dir.get(proposal_id)
                if watch_dir is not None:
                    # The run's own Session, so a correction is recorded
                    # against the taxonomy that actually produced this
                    # proposal - not whatever the config says now, which a
                    # taxonomy edit in another tab may already have changed.
                    state.session.record_correction(proposal, watch_dir)
            else:
                raise HTTPException(status_code=400, detail=f"unknown action {body.action!r}")

            return _proposal_json(proposal_id, proposal, state.confidence_threshold)

    @app.post("/api/execute")
    def execute_approved():
        with state.lock:
            if not state.plans:
                raise HTTPException(status_code=400, detail="no plan to execute - call /api/run first")

            results = []
            for plan in state.plans:
                report = decisions.execute(plan)
                results.append({
                    "batch_id": plan.batch_id,
                    "moved": len(report.moved),
                    "failures": [{"source": str(p.source), "error": str(e)} for p, e in report.failures],
                })

            state.clear()
            return {"results": results}

    @app.post("/api/undo")
    def undo(body: UndoRequest = UndoRequest()):
        try:
            decisions.undo(body.batch_id)
        except UndoFailed as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"status": "undone"}

    @app.get("/api/corrections")
    def list_corrections():
        return [
            {"original": original, "corrected": corrected, "count": count, "snippet": snippet}
            for (original, corrected), count, snippet in decisions.corrections_summary()
        ]

    # --- taxonomy/rules management - thin wrappers around config.py's own
    # already-validated, atomically-written, auto-backed-up CRUD functions.
    # Passing the same config_path this server was started with (not
    # re-resolving independently) matters: it's what guarantees an edit here
    # lands in the exact file /api/run actually reads, not some other one.

    @app.get("/api/taxonomy")
    def list_taxonomy():
        try:
            config = load_config(config_path)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return [{"category": category, "hint": hint} for category, hint in config.taxonomy.items()]

    @app.post("/api/taxonomy")
    def create_taxonomy_category(body: TaxonomyEntry):
        try:
            add_category(body.category, body.hint, config_path)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"status": "added"}

    @app.put("/api/taxonomy/{category:path}")
    def update_taxonomy_category(category: str, body: HintUpdate):
        try:
            edit_category(category, body.hint, config_path)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"status": "updated"}

    @app.delete("/api/taxonomy/{category:path}")
    def delete_taxonomy_category(category: str):
        try:
            remove_category(category, config_path)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"status": "removed"}

    @app.get("/api/rules")
    def list_rules():
        try:
            config = load_config(config_path)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return [{"pattern": pattern, "category": category} for pattern, category in config.custom_rules]

    @app.post("/api/rules")
    def create_rule(body: RuleEntry):
        try:
            add_rule(body.pattern, body.category, config_path)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"status": "added"}

    @app.put("/api/rules/{pattern:path}")
    def update_rule(pattern: str, body: RuleCategoryUpdate):
        try:
            edit_rule(pattern, body.category, config_path)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"status": "updated"}

    @app.delete("/api/rules/{pattern:path}")
    def delete_rule(pattern: str):
        try:
            remove_rule(pattern, config_path)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"status": "removed"}

    @app.get("/api/batches")
    def list_batches():
        return [
            {
                "batch_id": b.batch_id,
                "timestamp": b.timestamp.isoformat(),
                "file_count": b.file_count,
                "reverted_count": b.reverted_count,
            }
            for b in decisions.batches()
        ]

    if _STATIC_DIR.exists():
        # Mounted last, and only at "/" (a catch-all), so it never shadows
        # the /api/* routes registered above - Starlette matches routes in
        # registration order.
        app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")

    return app


def _proposal_json(proposal_id: int, proposal: Proposal, confidence_threshold: float = 0.0) -> dict:
    return {
        "id": proposal_id,
        "source": str(proposal.source),
        "destination": str(proposal.final_destination),
        "category": proposal.category,
        "reason": proposal.reason,
        "confidence": proposal.confidence,
        "duplicate_note": proposal.duplicate_note,
        "renamed": proposal.final_destination.name != proposal.source.name,
        "approved": proposal.approved,
        "needs_review": proposal.category == HANDWRITING_REVIEW_CATEGORY,
        "low_confidence": proposal.confidence < confidence_threshold,
    }
