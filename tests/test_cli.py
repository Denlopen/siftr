from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

import siftr.core.classifier as classifier_module
import siftr.interfaces.cli as cli_module
from siftr.ai.ollama_client import OllamaError
from siftr.core.classifier import (
    CustomRuleClassifier,
    DeferringClassifier,
    HybridClassifier,
    RuleBasedClassifier,
    wants_content_aware_classification,
)
from siftr.interfaces.cli import ReviewAborted, app, review_plan
from siftr.models import FileRecord, Plan, Proposal
from siftr.storage.cache import CachingClassifier
from siftr.storage.corrections import CorrectionLog
from siftr.storage.dismissed import DismissalLog


def _scripted_input(monkeypatch, *responses):
    it = iter(responses)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))


def _proposal(watch_dir: Path, name: str, confidence: float = 1.0) -> Proposal:
    return Proposal(
        source=watch_dir / name,
        destination=watch_dir / "Images" / "Photos" / name,
        category="Images/Photos",
        reason="test",
        confidence=confidence,
    )


def _plan(*proposals: Proposal) -> Plan:
    return Plan(batch_id="batch-1", created_at=datetime.now(), proposals=list(proposals))


# --- review_plan (unit level, scripted input()) --------------------------


def test_yes_approves(tmp_path, monkeypatch):
    proposal = _proposal(tmp_path, "a.jpg")
    _scripted_input(monkeypatch, "y")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)

    assert proposal.approved is True


def test_no_rejects(tmp_path, monkeypatch):
    proposal = _proposal(tmp_path, "a.jpg")
    _scripted_input(monkeypatch, "n")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)

    assert proposal.approved is False


def test_all_approves_every_remaining_proposal_without_more_prompts(tmp_path, monkeypatch):
    proposals = [_proposal(tmp_path, n) for n in ("a.jpg", "b.jpg", "c.jpg")]
    _scripted_input(monkeypatch, "a")  # only one answer provided - "n"/"y" would raise StopIteration if asked again

    review_plan(_plan(*proposals), tmp_path, confidence_threshold=0.6)

    assert all(p.approved is True for p in proposals)


def test_quit_raises_and_leaves_remaining_proposals_undecided(tmp_path, monkeypatch):
    proposals = [_proposal(tmp_path, n) for n in ("a.jpg", "b.jpg")]
    _scripted_input(monkeypatch, "y", "q")

    with pytest.raises(ReviewAborted):
        review_plan(_plan(*proposals), tmp_path, confidence_threshold=0.6)

    assert proposals[0].approved is True
    assert proposals[1].approved is None


def test_edit_sets_destination_relative_to_watch_dir(tmp_path, monkeypatch):
    proposal = _proposal(tmp_path, "a.jpg")
    _scripted_input(monkeypatch, "e", "Images/Renamed/a.jpg")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)

    assert proposal.approved is True
    assert proposal.edited_destination == tmp_path / "Images" / "Renamed" / "a.jpg"


TAXONOMY_FOR_CORRECTIONS = {"Images/Photos": "photos", "Documents/Forms": "forms"}


def test_edit_to_a_different_taxonomy_category_logs_a_correction(tmp_path, monkeypatch):
    proposal = _proposal(tmp_path, "a.jpg")
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    _scripted_input(monkeypatch, "e", "Documents/Forms/a.jpg")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6, taxonomy=TAXONOMY_FOR_CORRECTIONS, correction_log=log)

    [correction] = log.all()
    assert correction.original_category == "Images/Photos"
    assert correction.corrected_category == "Documents/Forms"


def test_edit_within_the_same_category_does_not_log_a_correction(tmp_path, monkeypatch):
    proposal = _proposal(tmp_path, "a.jpg")
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    _scripted_input(monkeypatch, "e", "Images/Photos/renamed.jpg")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6, taxonomy=TAXONOMY_FOR_CORRECTIONS, correction_log=log)

    assert log.all() == []


def test_edit_to_a_non_taxonomy_folder_does_not_log_a_correction(tmp_path, monkeypatch):
    proposal = _proposal(tmp_path, "a.jpg")
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    _scripted_input(monkeypatch, "e", "SomeRandomFolder/a.jpg")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6, taxonomy=TAXONOMY_FOR_CORRECTIONS, correction_log=log)

    assert log.all() == []


def test_edit_outside_watch_dir_does_not_log_a_correction(tmp_path, monkeypatch):
    proposal = _proposal(tmp_path, "a.jpg")
    log = CorrectionLog(tmp_path / "corrections.jsonl")
    elsewhere = tmp_path.parent / "elsewhere" / "a.jpg"
    _scripted_input(monkeypatch, "e", str(elsewhere))

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6, taxonomy=TAXONOMY_FOR_CORRECTIONS, correction_log=log)

    assert log.all() == []


def test_review_plan_without_taxonomy_or_correction_log_never_logs_or_raises(tmp_path, monkeypatch):
    # backward-compatible default: no correction tracking unless explicitly wired in
    proposal = _proposal(tmp_path, "a.jpg")
    _scripted_input(monkeypatch, "e", "Documents/Forms/a.jpg")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)  # must not raise

    assert proposal.approved is True


# --- dismissal logging (siftr run's "don't ask about this file again") ----


def test_rejecting_a_proposal_logs_a_dismissal(tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"fake image bytes")
    proposal = _proposal(tmp_path, "a.jpg")
    log = DismissalLog(tmp_path / "dismissed.jsonl")
    _scripted_input(monkeypatch, "n")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6, dismissal_log=log)

    [dismissal] = log.all()
    assert dismissal.source_name == "a.jpg"
    assert dismissal.category == "Images/Photos"


def test_approving_a_proposal_does_not_log_a_dismissal(tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"fake image bytes")
    proposal = _proposal(tmp_path, "a.jpg")
    log = DismissalLog(tmp_path / "dismissed.jsonl")
    _scripted_input(monkeypatch, "y")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6, dismissal_log=log)

    assert log.all() == []


def test_rejecting_a_proposal_without_a_dismissal_log_never_raises(tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"fake image bytes")
    proposal = _proposal(tmp_path, "a.jpg")
    _scripted_input(monkeypatch, "n")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)  # must not raise

    assert proposal.approved is False


def test_rejecting_a_proposal_whose_source_no_longer_exists_does_not_raise(tmp_path, monkeypatch):
    proposal = _proposal(tmp_path, "gone.jpg")  # never created on disk
    log = DismissalLog(tmp_path / "dismissed.jsonl")
    _scripted_input(monkeypatch, "n")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6, dismissal_log=log)  # must not raise

    assert log.all() == []


def test_unrecognized_input_reprompts_instead_of_crashing(tmp_path, monkeypatch):
    proposal = _proposal(tmp_path, "a.jpg")
    _scripted_input(monkeypatch, "bogus", "y")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)

    assert proposal.approved is True


# --- [o]pen (view the real file before deciding) ---------------------------


def test_open_does_not_decide_and_reprompts_for_the_same_proposal(tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"fake image bytes")
    proposal = _proposal(tmp_path, "a.jpg")
    monkeypatch.setattr(cli_module.sys, "platform", "linux")
    monkeypatch.setattr(cli_module.subprocess, "run", lambda *a, **k: None)
    _scripted_input(monkeypatch, "o", "y")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)

    assert proposal.approved is True  # "o" alone never decides anything on its own


def test_open_on_linux_calls_xdg_open(tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"fake image bytes")
    proposal = _proposal(tmp_path, "a.jpg")
    calls = []
    monkeypatch.setattr(cli_module.sys, "platform", "linux")
    monkeypatch.setattr(cli_module.subprocess, "run", lambda args, **k: calls.append(args))
    _scripted_input(monkeypatch, "o", "y")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)

    assert calls == [["xdg-open", str(tmp_path / "a.jpg")]]


def test_open_on_macos_calls_open(tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"fake image bytes")
    proposal = _proposal(tmp_path, "a.jpg")
    calls = []
    monkeypatch.setattr(cli_module.sys, "platform", "darwin")
    monkeypatch.setattr(cli_module.subprocess, "run", lambda args, **k: calls.append(args))
    _scripted_input(monkeypatch, "o", "y")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)

    assert calls == [["open", str(tmp_path / "a.jpg")]]


def test_open_on_windows_calls_os_startfile(tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"fake image bytes")
    proposal = _proposal(tmp_path, "a.jpg")
    calls = []
    monkeypatch.setattr(cli_module.sys, "platform", "win32")
    monkeypatch.setattr(cli_module.os, "startfile", lambda path: calls.append(path), raising=False)
    _scripted_input(monkeypatch, "o", "y")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)

    assert calls == [str(tmp_path / "a.jpg")]


def test_open_on_a_missing_file_prints_a_message_and_never_shells_out(tmp_path, monkeypatch, capsys):
    proposal = _proposal(tmp_path, "gone.jpg")  # never created on disk
    calls = []
    monkeypatch.setattr(cli_module.subprocess, "run", lambda *a, **k: calls.append(a))
    _scripted_input(monkeypatch, "o", "y")

    review_plan(_plan(proposal), tmp_path, confidence_threshold=0.6)

    assert calls == []
    assert "no longer exists" in capsys.readouterr().out


# --- _print_proposal (handwriting-review display) --------------------------


def test_handwriting_flagged_proposal_gets_a_distinct_review_line(tmp_path, capsys):
    proposal = Proposal(
        source=tmp_path / "note.jpg",
        destination=tmp_path / "Needs Review" / "Handwriting" / "note.jpg",
        category="Needs Review/Handwriting",
        reason="the vision model detected handwriting",
        confidence=1.0,
    )

    cli_module._print_proposal(1, 1, proposal, tmp_path, confidence_threshold=0.6)

    out = capsys.readouterr().out
    assert "FLAGGED FOR REVIEW" in out
    assert "handwriting" in out.lower()


def test_ordinary_proposal_has_no_review_line(tmp_path, capsys):
    proposal = _proposal(tmp_path, "a.jpg")

    cli_module._print_proposal(1, 1, proposal, tmp_path, confidence_threshold=0.6)

    out = capsys.readouterr().out
    assert "FLAGGED FOR REVIEW" not in out


# --- _print_proposal (duplicate-note display) -------------------------------


def test_proposal_with_a_duplicate_note_gets_a_distinct_line(tmp_path, capsys):
    proposal = _proposal(tmp_path, "a.pdf")
    proposal.duplicate_note = "possible duplicate of 'b.pdf' - this one is older, you decide which to keep"

    cli_module._print_proposal(1, 1, proposal, tmp_path, confidence_threshold=0.6)

    out = capsys.readouterr().out
    assert "POSSIBLE DUPLICATE" in out
    assert "b.pdf" in out


def test_ordinary_proposal_has_no_duplicate_line(tmp_path, capsys):
    proposal = _proposal(tmp_path, "a.jpg")

    cli_module._print_proposal(1, 1, proposal, tmp_path, confidence_threshold=0.6)

    out = capsys.readouterr().out
    assert "POSSIBLE DUPLICATE" not in out


# --- full CLI, end to end (real files, real config, real approval flow) --


@pytest.fixture
def isolated_journal(tmp_path, monkeypatch):
    """The CLI's real default journal/corrections/dismissals paths live
    under the actual user's home directory - never let a test write there.
    Redirect all three into tmp_path for the duration of the test (run()
    touches all of them - corrections only on an [e]dit to a different
    category, dismissals only on [n]o)."""
    journal_path = tmp_path / "journal.jsonl"
    monkeypatch.setattr(cli_module, "_DEFAULT_JOURNAL_PATH", journal_path)
    monkeypatch.setattr(cli_module, "_DEFAULT_CORRECTIONS_PATH", tmp_path / "corrections.jsonl")
    monkeypatch.setattr(cli_module, "_DEFAULT_DISMISSALS_PATH", tmp_path / "dismissed.jsonl")
    return journal_path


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


# --- taxonomy test (classify one file, no move/cache/journal writes) -----


def test_taxonomy_test_prints_category_confidence_and_reason(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["taxonomy", "test", str(watch_dir / "backup.zip"), "--config", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "category: Code/Archives" in result.output
    assert "confidence: 100%" in result.output
    assert "reason:" in result.output


def test_taxonomy_test_does_not_move_or_journal_anything(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["taxonomy", "test", str(watch_dir / "backup.zip"), "--config", str(config_path)])

    assert result.exit_code == 0, result.output
    assert (watch_dir / "backup.zip").exists()
    assert not (watch_dir / "Code" / "Archives" / "backup.zip").exists()
    assert not isolated_journal.exists()


def test_taxonomy_test_on_a_nonexistent_file_exits_nonzero(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["taxonomy", "test", str(watch_dir / "missing.zip"), "--config", str(config_path)])

    assert result.exit_code != 0


# --- taxonomy list/add/edit/remove (advance-mode taxonomy editing) --------


def test_taxonomy_list_prints_every_category_and_hint(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["taxonomy", "list", "--config", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "Code/Archives" in result.output
    assert "zipped repos, source archives" in result.output


def test_taxonomy_add_then_list_shows_the_new_category(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    add_result = runner.invoke(
        app, ["taxonomy", "add", "Documents/Contracts", "signed agreements", "--config", str(config_path)]
    )
    assert add_result.exit_code == 0, add_result.output

    list_result = runner.invoke(app, ["taxonomy", "list", "--config", str(config_path)])
    assert "Documents/Contracts" in list_result.output
    assert "signed agreements" in list_result.output


def test_taxonomy_add_a_duplicate_category_exits_nonzero(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["taxonomy", "add", "Code/Archives", "new hint", "--config", str(config_path)])

    assert result.exit_code != 0
    assert "already exists" in result.output


def test_taxonomy_edit_changes_the_hint(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    edit_result = runner.invoke(
        app, ["taxonomy", "edit", "Code/Archives", "only real zipped repos", "--config", str(config_path)]
    )
    assert edit_result.exit_code == 0, edit_result.output

    list_result = runner.invoke(app, ["taxonomy", "list", "--config", str(config_path)])
    assert "only real zipped repos" in list_result.output
    assert "zipped repos, source archives" not in list_result.output


def test_taxonomy_edit_an_unknown_category_exits_nonzero(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["taxonomy", "edit", "Documents/Contracts", "hint", "--config", str(config_path)])

    assert result.exit_code != 0
    assert "no such category" in result.output


def test_taxonomy_remove_deletes_the_category(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
watch_dirs:
  - {watch_dir}
taxonomy:
  Code/Archives: "zipped repos, source archives"
  Documents/Forms: "forms"
confidence_threshold: 0.6
"""
    )
    runner = CliRunner()

    remove_result = runner.invoke(app, ["taxonomy", "remove", "Documents/Forms", "--config", str(config_path)])
    assert remove_result.exit_code == 0, remove_result.output

    list_result = runner.invoke(app, ["taxonomy", "list", "--config", str(config_path)])
    assert "Documents/Forms" not in list_result.output
    assert "Code/Archives" in list_result.output


def test_taxonomy_remove_the_last_category_exits_nonzero(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["taxonomy", "remove", "Code/Archives", "--config", str(config_path)])

    assert result.exit_code != 0
    assert "last remaining category" in result.output


# --- rules list/add/edit/remove (custom filename rules, ahead of the LLM) --


def test_rules_list_on_an_empty_config_says_so(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["rules", "list", "--config", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "no custom rules configured" in result.output


def test_rules_add_then_list_shows_the_new_rule(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    add_result = runner.invoke(app, ["rules", "add", "*.ics", "Calendar", "--config", str(config_path)])
    assert add_result.exit_code == 0, add_result.output

    list_result = runner.invoke(app, ["rules", "list", "--config", str(config_path)])
    assert "*.ics -> Calendar" in list_result.output


def test_rules_add_a_duplicate_pattern_exits_nonzero(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()
    runner.invoke(app, ["rules", "add", "*.ics", "Calendar", "--config", str(config_path)])

    result = runner.invoke(app, ["rules", "add", "*.ics", "Work Calendar", "--config", str(config_path)])

    assert result.exit_code != 0
    assert "already exists" in result.output


def test_rules_edit_changes_the_category(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()
    runner.invoke(app, ["rules", "add", "*.ics", "Calendar", "--config", str(config_path)])

    edit_result = runner.invoke(app, ["rules", "edit", "*.ics", "Work Calendar", "--config", str(config_path)])
    assert edit_result.exit_code == 0, edit_result.output

    list_result = runner.invoke(app, ["rules", "list", "--config", str(config_path)])
    assert "*.ics -> Work Calendar" in list_result.output


def test_rules_edit_an_unknown_pattern_exits_nonzero(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["rules", "edit", "*.ics", "Calendar", "--config", str(config_path)])

    assert result.exit_code != 0
    assert "no rule for pattern" in result.output


def test_rules_remove_deletes_the_rule(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()
    runner.invoke(app, ["rules", "add", "*.ics", "Calendar", "--config", str(config_path)])

    remove_result = runner.invoke(app, ["rules", "remove", "*.ics", "--config", str(config_path)])
    assert remove_result.exit_code == 0, remove_result.output

    list_result = runner.invoke(app, ["rules", "list", "--config", str(config_path)])
    assert "no custom rules configured" in list_result.output


def test_rules_remove_an_unknown_pattern_exits_nonzero(tmp_path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["rules", "remove", "*.ics", "--config", str(config_path)])

    assert result.exit_code != 0
    assert "no rule for pattern" in result.output


def test_run_then_undo_end_to_end_on_real_files(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    run_result = runner.invoke(app, ["run", "--config", str(config_path)], input="y\n")

    assert run_result.exit_code == 0, run_result.output
    assert not (watch_dir / "backup.zip").exists()
    assert (watch_dir / "Code" / "Archives" / "backup.zip").read_text() == "archive bytes"

    undo_result = runner.invoke(app, ["undo"])

    assert undo_result.exit_code == 0, undo_result.output
    assert (watch_dir / "backup.zip").read_text() == "archive bytes"
    assert not (watch_dir / "Code" / "Archives" / "backup.zip").exists()


def test_run_rejecting_a_proposal_leaves_the_file_untouched(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["run", "--config", str(config_path)], input="n\n")

    assert result.exit_code == 0, result.output
    assert (watch_dir / "backup.zip").exists()


def test_a_rejected_file_is_not_reproposed_on_the_next_run(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    first = runner.invoke(app, ["run", "--config", str(config_path)], input="n\n")
    assert first.exit_code == 0, first.output

    second = runner.invoke(app, ["run", "--config", str(config_path)])  # no input needed this time

    assert second.exit_code == 0, second.output
    assert "nothing to organize" in second.output
    assert "1 previously-rejected file(s)" in second.output


def test_include_rejected_reproposes_a_previously_rejected_file(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    runner.invoke(app, ["run", "--config", str(config_path)], input="n\n")

    result = runner.invoke(app, ["run", "--config", str(config_path), "--include-rejected"], input="y\n")

    assert result.exit_code == 0, result.output
    assert "previously-rejected" not in result.output
    assert (watch_dir / "Code" / "Archives" / "backup.zip").exists()


def test_run_passes_the_configured_max_concurrency_to_build_plan(tmp_path, isolated_journal, monkeypatch):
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
confidence_threshold: 0.6
classifier:
  max_concurrency: 7
"""
    )
    seen_kwargs = {}
    real_build_plan = cli_module.planner.build_plan

    def _spy(*args, **kwargs):
        seen_kwargs.update(kwargs)
        return real_build_plan(*args, **kwargs)

    monkeypatch.setattr(cli_module.planner, "build_plan", _spy)

    CliRunner().invoke(app, ["run", "--config", str(config_path)], input="y\n")

    assert seen_kwargs.get("max_workers") == 7


def test_run_reports_nothing_to_organize_when_no_files_match(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "notes.xyz").write_text("no rule matches this extension")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["run", "--config", str(config_path)])  # no input needed - nothing to review

    assert result.exit_code == 0, result.output
    assert "nothing to organize" in result.output
    assert (watch_dir / "notes.xyz").exists()


def test_run_shows_classification_progress(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "a.zip").write_text("archive one")
    (watch_dir / "b.zip").write_text("archive two")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["run", "--config", str(config_path)], input="a\n")

    assert result.exit_code == 0, result.output
    assert "classifying... 1/2" in result.output
    assert "classifying... 2/2" in result.output


def test_run_shows_no_progress_line_when_nothing_to_classify(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()

    result = runner.invoke(app, ["run", "--config", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "classifying..." not in result.output


def test_undo_on_empty_journal_exits_nonzero_with_a_clear_message(tmp_path, isolated_journal):
    result = CliRunner().invoke(app, ["undo"])

    assert result.exit_code == 1
    assert "undo failed" in result.output


def test_undo_list_on_empty_journal_says_so_without_erroring(tmp_path, isolated_journal):
    result = CliRunner().invoke(app, ["undo", "--list"])

    assert result.exit_code == 0
    assert "no batches recorded" in result.output


def test_undo_list_shows_the_batch_after_a_run(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()
    runner.invoke(app, ["run", "--config", str(config_path)], input="y\n")

    result = runner.invoke(app, ["undo", "--list"])

    assert result.exit_code == 0
    assert "1 file(s)" in result.output
    assert "active" in result.output


def test_undo_list_never_undoes_anything(tmp_path, isolated_journal):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "backup.zip").write_text("archive bytes")
    config_path = _write_config(tmp_path, watch_dir)
    runner = CliRunner()
    runner.invoke(app, ["run", "--config", str(config_path)], input="y\n")

    runner.invoke(app, ["undo", "--list"])

    assert (watch_dir / "Code" / "Archives" / "backup.zip").exists()
    assert not (watch_dir / "backup.zip").exists()


# --- corrections command -----------------------------------------------------


@pytest.fixture
def isolated_corrections(tmp_path, monkeypatch):
    path = tmp_path / "corrections.jsonl"
    monkeypatch.setattr(cli_module, "_DEFAULT_CORRECTIONS_PATH", path)
    return path


def test_corrections_command_on_empty_log(isolated_corrections):
    result = CliRunner().invoke(app, ["corrections"])

    assert result.exit_code == 0
    assert "no corrections recorded" in result.output


def test_corrections_command_shows_recorded_pairs(isolated_corrections):
    log = CorrectionLog(isolated_corrections)
    log.append(cli_module.Correction(
        original_category="University/Lecture Materials",
        corrected_category="University/Coursework",
        content_snippet="test",
        timestamp=datetime.now(),
    ))

    result = CliRunner().invoke(app, ["corrections"])

    assert result.exit_code == 0
    assert "University/Lecture Materials -> University/Coursework: 1 time(s)" in result.output


def test_corrections_command_shows_a_content_snippet_preview(isolated_corrections):
    log = CorrectionLog(isolated_corrections)
    log.append(cli_module.Correction(
        original_category="University/Lecture Materials",
        corrected_category="University/Coursework",
        content_snippet="Tutorial 5\nSTUDENT DETAILS: JANE STUDENT, MATRIC NO X123456",
        timestamp=datetime.now(),
    ))

    result = CliRunner().invoke(app, ["corrections"])

    assert result.exit_code == 0
    assert 'e.g. "Tutorial 5 STUDENT DETAILS: JANE STUDENT' in result.output


def test_corrections_command_truncates_a_long_snippet_preview(isolated_corrections):
    log = CorrectionLog(isolated_corrections)
    log.append(cli_module.Correction(
        original_category="A", corrected_category="B", content_snippet="x" * 200, timestamp=datetime.now(),
    ))

    result = CliRunner().invoke(app, ["corrections"])

    assert "x" * 200 not in result.output
    assert "..." in result.output


def test_corrections_command_has_no_preview_line_when_snippet_is_none(isolated_corrections):
    log = CorrectionLog(isolated_corrections)
    log.append(cli_module.Correction(
        original_category="A", corrected_category="B", content_snippet=None, timestamp=datetime.now(),
    ))

    result = CliRunner().invoke(app, ["corrections"])

    assert "e.g." not in result.output


def test_run_fails_fast_with_a_clear_message_when_ollama_is_unavailable(tmp_path, isolated_journal, monkeypatch):
    # A whole run must not silently classify nothing when the backend is
    # broken (e.g. model not pulled) - it should fail before scanning, with
    # a message that says why, instead of quietly reporting "nothing to
    # organize" like an empty folder would.
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "invoice.pdf").write_text("not touched")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
watch_dirs:
  - {watch_dir}
taxonomy:
  Documents/Invoices: "receipts, invoices, bills"
classifier:
  backend: ollama
  model: this-model-does-not-exist
"""
    )

    def _boom(model, timeout_seconds=None):
        raise OllamaError(f"ollama model {model!r} isn't available")

    monkeypatch.setattr(classifier_module.ollama_client, "ensure_model_available", _boom)

    result = CliRunner().invoke(app, ["run", "--config", str(config_path)])

    assert result.exit_code == 1
    assert "cannot start" in result.output
    assert "this-model-does-not-exist" in result.output
    assert (watch_dir / "invoice.pdf").exists()  # never even scanned


def test_run_prints_a_distinct_message_for_files_that_fail_to_classify(tmp_path, isolated_journal, monkeypatch):
    # A per-file technical failure (Ollama unreachable mid-batch) must not
    # look the same as "nothing in the taxonomy fit" - see the classifier's
    # Suggestion.failed flag and planner.py's Plan.failures.
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "invoice.pdf").write_text("not touched")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
watch_dirs:
  - {watch_dir}
taxonomy:
  Documents/Invoices: "receipts, invoices, bills"
classifier:
  backend: ollama
  model: some-model
"""
    )
    monkeypatch.setattr(
        classifier_module.ollama_client, "ensure_model_available", lambda model, timeout_seconds=None: None
    )

    def _boom(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        raise OllamaError("connection refused")

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _boom)

    result = CliRunner().invoke(app, ["run", "--config", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "1 file(s) failed to classify due to an error" in result.output
    assert "invoice.pdf" in result.output
    assert "connection refused" in result.output
    assert (watch_dir / "invoice.pdf").exists()  # never touched - a failure never becomes a move


# --- _build_classifier ------------------------------------------------------


def _config(**overrides):
    from siftr.config import Config

    defaults = dict(
        watch_dirs=[Path("~/Downloads")],
        ignore_patterns=[],
        taxonomy={"Images/Photos": "photos"},
        custom_rules=[],
        confidence_threshold=0.6,
        classifier_backend="rules",
        classifier_model="llama3.2",
        classifier_timeout_seconds=30.0,
        classifier_vision_model=None,
        classifier_max_concurrency=4,
        classifier_suggest_filenames_text=False,
        classifier_suggest_filenames_vision=False,
        classifier_flag_handwriting=False,
    )
    return Config(**{**defaults, **overrides})


def test_rules_backend_is_not_wrapped_in_a_cache():
    classifier = cli_module._build_classifier(_config(classifier_backend="rules"))

    assert isinstance(classifier, RuleBasedClassifier)


def test_no_custom_rules_configured_never_adds_a_wrapper():
    classifier = cli_module._build_classifier(_config(classifier_backend="rules", custom_rules=[]))

    assert isinstance(classifier, RuleBasedClassifier)  # not wrapped in a HybridClassifier for nothing


def test_custom_rules_are_tried_before_the_hardcoded_extension_rule():
    classifier = cli_module._build_classifier(
        _config(classifier_backend="rules", custom_rules=[("*.zip", "Backups")])
    )

    assert isinstance(classifier, HybridClassifier)
    assert isinstance(classifier.fast, CustomRuleClassifier)
    assert isinstance(classifier.fallback, RuleBasedClassifier)


def test_a_custom_rule_wins_over_the_hardcoded_extension_rule(tmp_path):
    # backup.zip would normally go to Code/Archives via RuleBasedClassifier's
    # hardcoded extension rule - a configured custom rule must override that
    classifier = cli_module._build_classifier(
        _config(classifier_backend="rules", custom_rules=[("*.zip", "Backups")])
    )
    record = FileRecord(
        path=tmp_path / "backup.zip", size_bytes=1, modified_at=datetime.now(), extension=".zip",
    )

    suggestion = classifier.classify(record, {"Backups": "zipped backups", "Code/Archives": "source archives"})

    assert suggestion.category == "Backups"


def test_ollama_backend_with_custom_rules_wraps_the_fast_path(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_module, "_DEFAULT_CACHE_PATH", tmp_path / "classify_cache.jsonl")

    classifier = cli_module._build_classifier(
        _config(classifier_backend="ollama", custom_rules=[("*.ics", "Calendar")])
    )

    assert isinstance(classifier, HybridClassifier)
    assert isinstance(classifier.fast, DeferringClassifier)  # the archive-peeking layer, outermost
    assert isinstance(classifier.fast.inner, HybridClassifier)  # custom rules -> extension rules
    assert isinstance(classifier.fast.inner.fast, CustomRuleClassifier)
    assert isinstance(classifier.fast.inner.fallback, RuleBasedClassifier)


def test_ollama_backend_tries_rules_first_then_a_cached_llm(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_module, "_DEFAULT_CACHE_PATH", tmp_path / "classify_cache.jsonl")

    classifier = cli_module._build_classifier(_config(classifier_backend="ollama"))

    assert isinstance(classifier, HybridClassifier)
    assert isinstance(classifier.fast, DeferringClassifier)
    assert classifier.fast.wants_fallback is wants_content_aware_classification
    assert isinstance(classifier.fast.inner, RuleBasedClassifier)
    assert isinstance(classifier.fallback, CachingClassifier)


def test_ollama_backend_with_a_vision_model_wraps_the_fast_path_so_vision_actually_runs(tmp_path, monkeypatch):
    # without this wrapper, RuleBasedClassifier's extension rule for images
    # always wins via HybridClassifier and the vision model (and anything
    # gated on it) never gets called for a real image file
    monkeypatch.setattr(cli_module, "_DEFAULT_CACHE_PATH", tmp_path / "classify_cache.jsonl")

    classifier = cli_module._build_classifier(_config(classifier_backend="ollama", classifier_vision_model="llava:7b"))

    assert isinstance(classifier, HybridClassifier)
    assert isinstance(classifier.fast, DeferringClassifier)
    assert classifier.fast.wants_fallback is wants_content_aware_classification
    assert isinstance(classifier.fast.inner, DeferringClassifier)  # the vision-predicate layer
    assert isinstance(classifier.fast.inner.inner, RuleBasedClassifier)


def test_ollama_backend_always_wraps_the_fast_path_so_archive_peeking_actually_runs(tmp_path, monkeypatch):
    # without this wrapper, RuleBasedClassifier's ".zip -> Code/Archives"
    # extension rule always wins via HybridClassifier and a peeked archive
    # listing (e.g. a zip full of photos) never gets a real classification
    monkeypatch.setattr(cli_module, "_DEFAULT_CACHE_PATH", tmp_path / "classify_cache.jsonl")

    classifier = cli_module._build_classifier(_config(classifier_backend="ollama"))

    assert isinstance(classifier.fast, DeferringClassifier)
    assert classifier.fast.wants_fallback is wants_content_aware_classification
