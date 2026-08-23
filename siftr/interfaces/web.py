"""Local web GUI - talks to core only via Plan/Proposal, same contract
cli.py follows. The only two things that differ from cli.py's run() are (1)
review happens one HTTP request at a time instead of one blocking terminal
loop, and (2) the current Plan(s) live in memory for the server process's
lifetime instead of a single function call - this is a single-user local
tool, not a multi-tenant service, so one in-memory state object per server
process is the right level of complexity, not a database.

Deliberately does not import anything from interfaces/cli.py (and vice
versa) - each interface should depend only on core/storage, never on each
other, so neither can develop a hidden coupling to the other's internals.
The classifier-composition helper below is a small, intentional duplicate
of cli.py's _build_classifier for exactly that reason.
"""

from __future__ import annotations

from datetime import datetime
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

_DEFAULT_JOURNAL_PATH = Path("~/.config/siftr/journal.jsonl").expanduser()
_DEFAULT_CACHE_PATH = Path("~/.config/siftr/classify_cache.jsonl").expanduser()
_DEFAULT_EXTRACTION_CACHE_PATH = Path("~/.config/siftr/extraction_cache.jsonl").expanduser()
_DEFAULT_CORRECTIONS_PATH = Path("~/.config/siftr/corrections.jsonl").expanduser()
_DEFAULT_DISMISSALS_PATH = Path("~/.config/siftr/dismissed.jsonl").expanduser()

_STATIC_DIR = Path(__file__).resolve().parent / "web_static"


def _build_fast_classifier(config: Config, cache_path: Path = _DEFAULT_CACHE_PATH) -> Classifier:
    fast: Classifier = RuleBasedClassifier()
    if config.custom_rules:
        fast = HybridClassifier(CustomRuleClassifier(config.custom_rules), fast)
    return fast


def _build_classifier(config: Config, cache_path: Path = _DEFAULT_CACHE_PATH) -> Classifier:
    # Mirrors interfaces/cli.py's _build_classifier exactly - see the module
    # docstring for why this is a small intentional duplicate rather than a
    # shared import between the two interfaces.
    if config.classifier_backend == "ollama":
        inner = OllamaClassifier(
            config.classifier_model,
            timeout_seconds=config.classifier_timeout_seconds,
            vision_model=config.classifier_vision_model,
            suggest_filenames_text=config.classifier_suggest_filenames_text,
            suggest_filenames_vision=config.classifier_suggest_filenames_vision,
            flag_handwriting=config.classifier_flag_handwriting,
        )
        cache = ClassificationCache(cache_path)
        cached = CachingClassifier(
            inner,
            cache,
            config.classifier_model,
            config.classifier_vision_model,
            config.classifier_suggest_filenames_text,
            config.classifier_suggest_filenames_vision,
            config.classifier_flag_handwriting,
        )
        fast = _build_fast_classifier(config, cache_path)
        if config.classifier_vision_model:
            vision_model = config.classifier_vision_model
            fast = DeferringClassifier(fast, lambda record: wants_vision_classification(record, vision_model))
        fast = DeferringClassifier(fast, wants_content_aware_classification)
        return HybridClassifier(fast, cached)
    return _build_fast_classifier(config, cache_path)


def _log_dismissal(proposal: Proposal, dismissal_log: DismissalLog) -> None:
    # Mirrors interfaces/cli.py's _log_dismissal exactly - see the module
    # docstring for why this is a small intentional duplicate.
    try:
        stat = proposal.source.stat()
    except OSError:
        return  # gone already somehow - nothing to remember
    record = FileRecord(
        path=proposal.source, size_bytes=stat.st_size,
        modified_at=datetime.fromtimestamp(stat.st_mtime), extension=proposal.source.suffix.lower(),
    )
    dismissal_log.append(DismissedFile(
        key=content_identity_key(record), source_name=proposal.source.name,
        category=proposal.category, timestamp=datetime.now(),
    ))


def _maybe_log_correction(
    proposal: Proposal, watch_dir: Path, taxonomy: dict[str, str], correction_log: CorrectionLog
) -> None:
    # Mirrors interfaces/cli.py's _maybe_log_correction exactly.
    if proposal.edited_destination is None:
        return
    try:
        relative = proposal.edited_destination.relative_to(watch_dir)
    except ValueError:
        return  # edited to somewhere outside watch_dir entirely
    corrected_category = relative.parent.as_posix()
    if corrected_category == proposal.category or corrected_category not in taxonomy:
        return
    correction_log.append(Correction(
        original_category=proposal.category, corrected_category=corrected_category,
        content_snippet=proposal.content_snippet, timestamp=datetime.now(),
    ))


class _State:
    """Everything held in memory between requests. One instance per running
    server (see create_app) - never a module-level singleton, so tests (and
    a future multi-instance use) get fully independent state.

    proposals is keyed by an id that counts up forever across the server's
    whole lifetime, never reset to 0 on a fresh /api/run - two browser tabs
    (or one tab that just hasn't refreshed) holding ids from a run that's
    since been replaced must get a clean 404 on the old id, never silently
    land on a same-numbered proposal from the new run instead."""

    def __init__(self) -> None:
        self.plans: list[Plan] = []
        self.proposals: dict[int, Proposal] = {}
        self.proposal_watch_dir: dict[int, Path] = {}
        self.taxonomy: dict[str, str] = {}
        self._next_id = 0

    def load(self, plans: list[Plan], watch_dirs: list[Path], taxonomy: dict[str, str]) -> None:
        self.plans = plans
        self.proposals = {}
        self.proposal_watch_dir = {}
        self.taxonomy = taxonomy
        for plan, watch_dir in zip(plans, watch_dirs):
            for proposal in plan.proposals:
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
    correction_log = CorrectionLog(corrections_path)
    dismissal_log = DismissalLog(dismissals_path)

    @app.middleware("http")
    async def _require_client_header(request: Request, call_next):
        if request.method in _STATE_CHANGING_METHODS and request.headers.get(_CLIENT_HEADER) != "1":
            return JSONResponse({"detail": "missing required client header"}, status_code=403)
        return await call_next(request)

    @app.post("/api/run")
    def run_scan(body: RunRequest = RunRequest()):
        if state.plans and not body.force:
            # A second scan before the first plan's decisions were executed
            # would otherwise silently throw away everything already
            # approved/rejected/edited, with no way to get it back - refuse
            # by default, same as this whole project refuses to discard a
            # human decision without being asked to.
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

        classifier = _build_classifier(config, cache_path)
        try:
            classifier.check_ready()
        except ClassifierUnavailable as e:
            raise HTTPException(status_code=503, detail=str(e)) from e

        extraction_cache = ExtractionCache(extraction_cache_path)
        dismissed_keys = set() if body.include_rejected else dismissal_log.dismissed_keys()
        build_threshold = 0.0 if body.show_all else config.confidence_threshold

        plans: list[Plan] = []
        used_watch_dirs: list[Path] = []
        directory_errors: list[str] = []
        skipped_rejected = 0
        for watch_dir in config.watch_dirs:
            try:
                scanned = scanner.scan(watch_dir, config.ignore_patterns)
            except scanner.WatchDirNotFound as e:
                # One misconfigured watch_dir must not silently look
                # identical to "nothing to organize" - report it, and keep
                # scanning any other configured watch_dirs.
                directory_errors.append(str(e))
                continue
            records = [cached_enrich(record, extraction_cache) for record in scanned]

            if dismissed_keys:
                kept = []
                for record in records:
                    if content_identity_key(record) in dismissed_keys:
                        skipped_rejected += 1
                    else:
                        kept.append(record)
                records = kept

            plan = planner.build_plan(
                records, watch_dir, classifier, config.taxonomy, build_threshold,
                max_workers=config.classifier_max_concurrency,
            )
            plans.append(plan)
            used_watch_dirs.append(watch_dir)

        state.load(plans, used_watch_dirs, config.taxonomy)
        return {
            "proposals": [_proposal_json(i, p) for i, p in state.proposals.items()],
            "failures": [{"name": name, "reason": reason} for plan in plans for name, reason in plan.failures],
            "directory_errors": directory_errors,
            "skipped_rejected": skipped_rejected,
        }

    @app.get("/api/proposals")
    def list_proposals():
        return {"proposals": [_proposal_json(i, p) for i, p in state.proposals.items()]}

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
        proposal = state.proposals.get(proposal_id)
        if proposal is None:
            raise HTTPException(status_code=404, detail="no such proposal")

        if body.action == "approve":
            proposal.approved = True
        elif body.action == "reject":
            proposal.approved = False
            _log_dismissal(proposal, dismissal_log)
        elif body.action == "edit":
            if not body.destination:
                raise HTTPException(status_code=400, detail="destination is required for an edit")
            proposal.edited_destination = Path(body.destination)
            proposal.approved = True
            watch_dir = state.proposal_watch_dir.get(proposal_id)
            if watch_dir is not None:
                _maybe_log_correction(proposal, watch_dir, state.taxonomy, correction_log)
        else:
            raise HTTPException(status_code=400, detail=f"unknown action {body.action!r}")

        return _proposal_json(proposal_id, proposal)

    @app.post("/api/execute")
    def execute_approved():
        if not state.plans:
            raise HTTPException(status_code=400, detail="no plan to execute - call /api/run first")

        journal = Journal(journal_path)
        results = []
        for plan in state.plans:
            failures = executor.execute(plan, journal)
            moved = sum(1 for p in plan.proposals if p.approved) - len(failures)
            results.append({
                "batch_id": plan.batch_id,
                "moved": moved,
                "failures": [{"source": str(p.source), "error": str(e)} for p, e in failures],
            })

        state.clear()
        return {"results": results}

    @app.post("/api/undo")
    def undo(body: UndoRequest = UndoRequest()):
        journal = Journal(journal_path)
        try:
            if body.batch_id:
                undo_batch(journal, body.batch_id)
            else:
                undo_last(journal)
        except UndoFailed as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"status": "undone"}

    @app.get("/api/corrections")
    def list_corrections():
        return [
            {"original": original, "corrected": corrected, "count": count, "snippet": snippet}
            for (original, corrected), count, snippet in correction_log.summarize()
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
        journal = Journal(journal_path)
        return [
            {
                "batch_id": b.batch_id,
                "timestamp": b.timestamp.isoformat(),
                "file_count": b.file_count,
                "reverted_count": b.reverted_count,
            }
            for b in journal.list_batches()
        ]

    if _STATIC_DIR.exists():
        # Mounted last, and only at "/" (a catch-all), so it never shadows
        # the /api/* routes registered above - Starlette matches routes in
        # registration order.
        app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")

    return app


def _proposal_json(proposal_id: int, proposal: Proposal) -> dict:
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
    }
