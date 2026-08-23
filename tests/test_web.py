from pathlib import Path

from fastapi.testclient import TestClient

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


def test_execute_without_the_client_header_is_rejected(tmp_path):
    # Regression test for a confirmed gap: this is exactly what a plain
    # cross-origin HTML form (or a no-cors fetch) auto-submitted from some
    # unrelated malicious webpage could send while `siftr web` happens to
    # be running in the same browser - no body, no custom header, nothing
    # a blind form submission could ever replicate.
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    app = create_app(
        config_path=config_path,
        journal_path=tmp_path / "journal.jsonl",
        cache_path=tmp_path / "classify_cache.jsonl",
        extraction_cache_path=tmp_path / "extraction_cache.jsonl",
    )
    bare_client = TestClient(app)  # deliberately no x-siftr-client header

    response = bare_client.post("/api/execute")

    assert response.status_code == 403


def test_undo_without_the_client_header_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    app = create_app(
        config_path=config_path,
        journal_path=tmp_path / "journal.jsonl",
        cache_path=tmp_path / "classify_cache.jsonl",
        extraction_cache_path=tmp_path / "extraction_cache.jsonl",
    )
    bare_client = TestClient(app)

    response = bare_client.post("/api/undo")

    assert response.status_code == 403


def test_run_without_the_client_header_is_rejected(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    app = create_app(
        config_path=config_path,
        journal_path=tmp_path / "journal.jsonl",
        cache_path=tmp_path / "classify_cache.jsonl",
        extraction_cache_path=tmp_path / "extraction_cache.jsonl",
    )
    bare_client = TestClient(app)

    response = bare_client.post("/api/run")

    assert response.status_code == 403


def test_get_requests_never_require_the_client_header(tmp_path):
    # Read-only endpoints aren't a CSRF target (nothing state-changing to
    # trigger), so they must stay usable without the header - e.g. a user
    # opening a file link directly.
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    app = create_app(
        config_path=config_path,
        journal_path=tmp_path / "journal.jsonl",
        cache_path=tmp_path / "classify_cache.jsonl",
        extraction_cache_path=tmp_path / "extraction_cache.jsonl",
    )
    bare_client = TestClient(app)

    assert bare_client.get("/api/proposals").status_code == 200
    assert bare_client.get("/api/batches").status_code == 200
