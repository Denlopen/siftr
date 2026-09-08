from pathlib import Path

from fastapi.testclient import TestClient

import siftr.core.classifier as classifier_module
from siftr.interfaces.web import create_app


def _write_config(tmp_path: Path, watch_dir: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
watch_dirs:
  - {watch_dir}
taxonomy:
  Code/Archives: "zipped repos, source archives"
confidence_threshold: 0.6
"""
    )
    return config_path


def _client_for(tmp_path: Path, config_path: Path) -> TestClient:
    app = create_app(
        config_path=config_path,
        journal_path=tmp_path / "journal.jsonl",
        cache_path=tmp_path / "classify_cache.jsonl",
        extraction_cache_path=tmp_path / "extraction_cache.jsonl",
        corrections_path=tmp_path / "corrections.jsonl",
        dismissals_path=tmp_path / "dismissed.jsonl",
    )
    # Every real request from the frontend carries this header (see
    # app.js's api() helper) - matching that here so the rest of this file
    # tests normal, legitimate usage. The CSRF protection itself (a request
    # *without* this header) gets its own dedicated tests further down.
    return TestClient(app, headers={"x-siftr-client": "1"})


def test_run_returns_a_proposal_for_a_matching_file(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.post("/api/run")

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["proposals"]) == 1
    proposal = body["proposals"][0]
    assert proposal["category"] == "Code/Archives"
    assert proposal["confidence"] == 1.0
    assert proposal["approved"] is None
    assert body["failures"] == []


def test_run_with_no_matching_files_returns_no_proposals(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.post("/api/run")

    assert response.status_code == 200, response.text
    assert response.json()["proposals"] == []


def test_run_with_a_nonexistent_watch_dir_reports_it_instead_of_looking_empty(tmp_path):
    missing_dir = tmp_path / "does_not_exist"
    config_path = _write_config(tmp_path, missing_dir)
    client = _client_for(tmp_path, config_path)

    response = client.post("/api/run")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["proposals"] == []
    assert len(body["directory_errors"]) == 1
    assert str(missing_dir) in body["directory_errors"][0]


# --- correction/dismissal logging (web review must log the same way the --
# --- CLI's [e]dit/[n]o do, or `siftr corrections`/--include-rejected only --
# --- ever reflect CLI sessions) --------------------------------------------


def test_reject_logs_a_dismissal(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]

    client.post(f"/api/proposals/{proposal_id}", json={"action": "reject"})

    from siftr.storage.dismissed import DismissalLog
    log = DismissalLog(tmp_path / "dismissed.jsonl")
    [dismissal] = log.all()
    assert dismissal.source_name == "backup.zip"


def test_edit_to_a_different_taxonomy_category_logs_a_correction(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
watch_dirs:
  - {watch_dir}
taxonomy:
  Code/Archives: "zipped repos, source archives"
  Documents/Invoices: "receipts, invoices, bills"
confidence_threshold: 0.6
"""
    )
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]

    new_destination = str(watch_dir / "Documents" / "Invoices" / "backup.zip")
    client.post(f"/api/proposals/{proposal_id}", json={"action": "edit", "destination": new_destination})

    from siftr.storage.corrections import CorrectionLog
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    [correction] = log.all()
    assert correction.original_category == "Code/Archives"
    assert correction.corrected_category == "Documents/Invoices"


def test_edit_within_the_same_category_does_not_log_a_correction(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]

    new_destination = str(watch_dir / "Code" / "Archives" / "renamed.zip")
    client.post(f"/api/proposals/{proposal_id}", json={"action": "edit", "destination": new_destination})

    from siftr.storage.corrections import CorrectionLog
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    assert log.all() == []


# --- show_all / include_rejected (web equivalents of --show-all / ---------
# --- --include-rejected) ---------------------------------------------------


def test_show_all_includes_a_below_threshold_proposal(tmp_path, monkeypatch):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "statement.pdf").write_text("looks like an invoice")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
watch_dirs:
  - {watch_dir}
taxonomy:
  Documents/Invoices: "receipts, invoices, bills"
confidence_threshold: 0.6
classifier:
  backend: ollama
  model: some-model
"""
    )
    monkeypatch.setattr(
        classifier_module.ollama_client, "ensure_model_available", lambda model, timeout_seconds=None: None
    )
    monkeypatch.setattr(
        classifier_module.ollama_client, "classify_json",
        lambda model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS: {
            "category": "Documents/Invoices", "confidence": 0.4, "reason": "unsure"
        },
    )
    client = _client_for(tmp_path, config_path)

    normal = client.post("/api/run").json()
    assert normal["proposals"] == []  # below the 0.6 threshold, hidden by default

    # no force needed: the run above proposed nothing, so nothing is pending
    shown = client.post("/api/run", json={"show_all": True}).json()
    assert len(shown["proposals"]) == 1
    assert shown["proposals"][0]["confidence"] == 0.4


def test_include_rejected_reproposes_a_previously_rejected_file(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]
    client.post(f"/api/proposals/{proposal_id}", json={"action": "reject"})
    client.post("/api/execute")  # clears the (now all-rejected) plan so a second /api/run isn't a 409

    without = client.post("/api/run").json()
    assert without["proposals"] == []
    assert without["skipped_rejected"] == 1

    # no force needed: the run above proposed nothing, so nothing is pending
    with_included = client.post("/api/run", json={"include_rejected": True}).json()
    assert len(with_included["proposals"]) == 1


# --- GET /api/corrections ---------------------------------------------------


def test_corrections_endpoint_reflects_web_edits(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
watch_dirs:
  - {watch_dir}
taxonomy:
  Code/Archives: "zipped repos, source archives"
  Documents/Invoices: "receipts, invoices, bills"
confidence_threshold: 0.6
"""
    )
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]
    new_destination = str(watch_dir / "Documents" / "Invoices" / "backup.zip")
    client.post(f"/api/proposals/{proposal_id}", json={"action": "edit", "destination": new_destination})

    response = client.get("/api/corrections")

    assert response.status_code == 200, response.text
    [entry] = response.json()
    assert entry["original"] == "Code/Archives"
    assert entry["corrected"] == "Documents/Invoices"
    assert entry["count"] == 1


def test_corrections_endpoint_is_empty_with_no_edits(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    assert client.get("/api/corrections").json() == []


# --- taxonomy/rules management (thin wrappers over config.py's own CRUD) --


def test_list_taxonomy(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.get("/api/taxonomy")

    assert response.status_code == 200, response.text
    assert response.json() == [{"category": "Code/Archives", "hint": "zipped repos, source archives"}]


def test_add_taxonomy_category_then_list_shows_it(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    add = client.post("/api/taxonomy", json={"category": "Documents/Invoices", "hint": "receipts, bills"})
    assert add.status_code == 200, add.text

    taxonomy = client.get("/api/taxonomy").json()
    assert {"category": "Documents/Invoices", "hint": "receipts, bills"} in taxonomy


def test_add_duplicate_taxonomy_category_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.post("/api/taxonomy", json={"category": "Code/Archives", "hint": "new hint"})

    assert response.status_code == 400
    assert "already exists" in response.json()["detail"]


def test_update_taxonomy_hint(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.put("/api/taxonomy/Code/Archives", json={"hint": "only real source archives"})

    assert response.status_code == 200, response.text
    taxonomy = client.get("/api/taxonomy").json()
    assert {"category": "Code/Archives", "hint": "only real source archives"} in taxonomy


def test_update_unknown_taxonomy_category_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.put("/api/taxonomy/Documents/Invoices", json={"hint": "x"})

    assert response.status_code == 400
    assert "no such category" in response.json()["detail"]


def test_delete_taxonomy_category(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
watch_dirs:
  - {watch_dir}
taxonomy:
  Code/Archives: "zipped repos, source archives"
  Documents/Invoices: "receipts, bills"
confidence_threshold: 0.6
"""
    )
    client = _client_for(tmp_path, config_path)

    response = client.delete("/api/taxonomy/Documents/Invoices")

    assert response.status_code == 200, response.text
    taxonomy = client.get("/api/taxonomy").json()
    assert taxonomy == [{"category": "Code/Archives", "hint": "zipped repos, source archives"}]


def test_delete_the_last_taxonomy_category_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.delete("/api/taxonomy/Code/Archives")

    assert response.status_code == 400
    assert "last remaining category" in response.json()["detail"]


def test_taxonomy_mutation_without_the_client_header_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    bare_client = TestClient(_bare_app(tmp_path, config_path))

    response = bare_client.post("/api/taxonomy", json={"category": "X", "hint": "y"})

    assert response.status_code == 403


def test_list_rules_is_empty_by_default(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    assert client.get("/api/rules").json() == []


def test_add_rule_then_list_shows_it(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    add = client.post("/api/rules", json={"pattern": "*.ics", "category": "Calendar"})
    assert add.status_code == 200, add.text

    assert client.get("/api/rules").json() == [{"pattern": "*.ics", "category": "Calendar"}]


def test_add_duplicate_rule_pattern_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    client.post("/api/rules", json={"pattern": "*.ics", "category": "Calendar"})

    response = client.post("/api/rules", json={"pattern": "*.ics", "category": "Other"})

    assert response.status_code == 400
    assert "already exists" in response.json()["detail"]


def test_update_rule_category(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    client.post("/api/rules", json={"pattern": "*.ics", "category": "Calendar"})

    response = client.put("/api/rules/*.ics", json={"category": "Work Calendar"})

    assert response.status_code == 200, response.text
    assert client.get("/api/rules").json() == [{"pattern": "*.ics", "category": "Work Calendar"}]


def test_delete_rule(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    client.post("/api/rules", json={"pattern": "*.ics", "category": "Calendar"})

    response = client.delete("/api/rules/*.ics")

    assert response.status_code == 200, response.text
    assert client.get("/api/rules").json() == []


def test_delete_unknown_rule_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.delete("/api/rules/*.ics")

    assert response.status_code == 400
    assert "no rule for pattern" in response.json()["detail"]


def test_approve_then_execute_moves_the_file(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]

    approve = client.post(f"/api/proposals/{proposal_id}", json={"action": "approve"})
    assert approve.status_code == 200, approve.text
    assert approve.json()["approved"] is True

    execute = client.post("/api/execute")
    assert execute.status_code == 200, execute.text
    assert execute.json()["results"][0]["moved"] == 1
    assert not (watch_dir / "backup.zip").exists()
    assert (watch_dir / "Code" / "Archives" / "backup.zip").read_text() == "archive bytes"


def test_reject_then_execute_leaves_the_file_untouched(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]

    client.post(f"/api/proposals/{proposal_id}", json={"action": "reject"})
    execute = client.post("/api/execute")

    assert execute.json()["results"][0]["moved"] == 0
    assert (watch_dir / "backup.zip").exists()


def test_edit_destination_then_execute_uses_the_edited_path(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]

    new_destination = str(watch_dir / "Code" / "Archives" / "renamed.zip")
    edit = client.post(f"/api/proposals/{proposal_id}", json={"action": "edit", "destination": new_destination})
    assert edit.status_code == 200, edit.text
    assert edit.json()["destination"] == new_destination
    assert edit.json()["approved"] is True  # an edit implies approval, same as the CLI's [e]dit

    client.post("/api/execute")

    assert (watch_dir / "Code" / "Archives" / "renamed.zip").read_text() == "archive bytes"


def test_edit_without_a_destination_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]

    response = client.post(f"/api/proposals/{proposal_id}", json={"action": "edit"})

    assert response.status_code == 400


def test_unknown_action_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]

    response = client.post(f"/api/proposals/{proposal_id}", json={"action": "maybe"})

    assert response.status_code == 400


def test_unknown_proposal_id_is_404(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.post("/api/proposals/0", json={"action": "approve"})

    assert response.status_code == 404


# --- GET /api/proposals/{id}/file (open the real file before deciding) ----


def test_get_file_serves_the_real_source_content(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]

    response = client.get(f"/api/proposals/{proposal_id}/file")

    assert response.status_code == 200
    assert response.content == b"archive bytes"


def test_get_file_for_an_unknown_proposal_is_404(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.get("/api/proposals/0/file")

    assert response.status_code == 404


def test_get_file_for_a_vanished_source_is_404(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]
    (watch_dir / "backup.zip").unlink()

    response = client.get(f"/api/proposals/{proposal_id}/file")

    assert response.status_code == 404


def test_execute_without_a_run_first_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.post("/api/execute")

    assert response.status_code == 400


def test_undo_after_execute_reverts_the_move(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]
    client.post(f"/api/proposals/{proposal_id}", json={"action": "approve"})
    client.post("/api/execute")

    undo = client.post("/api/undo", json={})

    assert undo.status_code == 200, undo.text
    assert (watch_dir / "backup.zip").exists()
    assert not (watch_dir / "Code" / "Archives" / "backup.zip").exists()


def test_undo_on_an_empty_journal_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)

    response = client.post("/api/undo", json={})

    assert response.status_code == 400


def test_list_batches_after_a_run(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]
    client.post(f"/api/proposals/{proposal_id}", json={"action": "approve"})
    client.post("/api/execute")

    response = client.get("/api/batches")

    assert response.status_code == 200, response.text
    [batch] = response.json()
    assert batch["file_count"] == 1
    assert batch["reverted_count"] == 0


def test_second_run_without_force_is_refused_while_a_plan_is_pending(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "a.zip").write_text("a")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    first = client.post("/api/run")
    assert len(first.json()["proposals"]) == 1

    second = client.post("/api/run")

    assert second.status_code == 409
    # the original proposal is untouched, still reachable by its id
    original_id = first.json()["proposals"][0]["id"]
    assert client.get("/api/proposals").json()["proposals"][0]["id"] == original_id


def test_second_run_with_force_discards_the_previous_plan(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "a.zip").write_text("a")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    client.post("/api/run")

    (watch_dir / "a.zip").unlink()
    second = client.post("/api/run", json={"force": True})

    assert second.status_code == 200, second.text
    assert second.json()["proposals"] == []


def test_run_is_allowed_again_after_the_previous_plan_was_executed(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "a.zip").write_text("a")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    proposal_id = client.post("/api/run").json()["proposals"][0]["id"]
    client.post(f"/api/proposals/{proposal_id}", json={"action": "approve"})
    client.post("/api/execute")

    second = client.post("/api/run")

    assert second.status_code == 200, second.text  # no pending plan left to conflict with


def test_a_stale_proposal_id_from_a_discarded_run_never_aliases_a_new_proposal(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "a.zip").write_text("a")
    config_path = _write_config(tmp_path, watch_dir)
    client = _client_for(tmp_path, config_path)
    stale_id = client.post("/api/run").json()["proposals"][0]["id"]

    (watch_dir / "b.zip").write_text("b")
    client.post("/api/run", json={"force": True})  # discards the first plan, ids keep counting up

    response = client.post(f"/api/proposals/{stale_id}", json={"action": "approve"})

    assert response.status_code == 404


# --- CSRF protection (a state-changing request needs the client header) ---


def _bare_app(tmp_path: Path, config_path: Path):
    return create_app(
        config_path=config_path,
        journal_path=tmp_path / "journal.jsonl",
        cache_path=tmp_path / "classify_cache.jsonl",
        extraction_cache_path=tmp_path / "extraction_cache.jsonl",
        corrections_path=tmp_path / "corrections.jsonl",
        dismissals_path=tmp_path / "dismissed.jsonl",
    )


def test_execute_without_the_client_header_is_rejected(tmp_path):
    # Regression test for a confirmed gap: this is exactly what a plain
    # cross-origin HTML form (or a no-cors fetch) auto-submitted from some
    # unrelated malicious webpage could send while `siftr web` happens to
    # be running in the same browser - no body, no custom header, nothing
    # a blind form submission could ever replicate.
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    bare_client = TestClient(_bare_app(tmp_path, config_path))  # deliberately no x-siftr-client header

    response = bare_client.post("/api/execute")

    assert response.status_code == 403


def test_undo_without_the_client_header_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    bare_client = TestClient(_bare_app(tmp_path, config_path))

    response = bare_client.post("/api/undo")

    assert response.status_code == 403


def test_run_without_the_client_header_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    bare_client = TestClient(_bare_app(tmp_path, config_path))

    response = bare_client.post("/api/run")

    assert response.status_code == 403


def test_get_requests_never_require_the_client_header(tmp_path):
    # Read-only endpoints aren't a CSRF target (nothing state-changing to
    # trigger), so they must stay usable without the header - e.g. a user
    # opening a file link directly.
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    bare_client = TestClient(_bare_app(tmp_path, config_path))

    assert bare_client.get("/api/proposals").status_code == 200
    assert bare_client.get("/api/batches").status_code == 200


# --- rescanning after a run that found nothing -------------------------------


def test_rescan_after_a_scan_that_found_nothing_is_not_refused(tmp_path):
    # The regression this exists for: the pending-work guard tested
    # state.plans, but a scan appends one (empty) Plan per watch dir even
    # when it proposes nothing. So after any empty scan every later rescan
    # answered "0 proposal(s) from a previous run haven't been executed
    # yet" - nothing pending, nothing to protect, and the GUI popped a
    # discard-confirm dialog on every press of Rescan from then on.
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "notes.txt").write_text("no rule matches a .txt")
    client = _client_for(tmp_path, _write_config(tmp_path, watch_dir))

    assert client.post("/api/run").json()["proposals"] == []

    second = client.post("/api/run")

    assert second.status_code == 200
    assert second.json()["proposals"] == []


def test_a_pending_proposal_still_refuses_a_second_run(tmp_path):
    # The guard itself must keep working - it's what stops a rescan from
    # silently discarding decisions you already made.
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    client = _client_for(tmp_path, _write_config(tmp_path, watch_dir))
    assert len(client.post("/api/run").json()["proposals"]) == 1

    assert client.post("/api/run").status_code == 409


def test_concurrent_runs_are_serialized_by_the_state_lock(tmp_path):
    # FastAPI runs a plain `def` endpoint in a threadpool, so two /api/run
    # calls could both pass the pending-work guard before either stored a
    # plan, leaving one run's proposals silently overwritten by the other.
    import threading

    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    client = _client_for(tmp_path, _write_config(tmp_path, watch_dir))

    statuses = []
    barrier = threading.Barrier(2)

    def _run():
        barrier.wait()
        statuses.append(client.post("/api/run").status_code)

    threads = [threading.Thread(target=_run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # exactly one wins; the other is refused rather than clobbering it
    assert sorted(statuses) == [200, 409]
