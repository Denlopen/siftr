"""Tests for the layer both interfaces drive.

The classifier-composition tests here used to live in test_cli.py, where
they asserted one of two identical implementations - test_web.py never
covered its copy at all. There is one implementation now, so there is one
suite.
"""

from datetime import datetime
from pathlib import Path

import pytest
import yaml

from siftr.ai import ollama_client
from siftr.config import Config, load_config
from siftr.core import scanner
from siftr.core.classifier import (
    CustomRuleResolver,
    ExtensionResolver,
    OllamaResolver,
    RoutingClassifier,
    Strategy,
)
from siftr.models import FileRecord, Proposal
from siftr.session import Session, StoragePaths, build_classifier
from siftr.storage.cache import CachingResolver
from siftr.storage.corrections import CorrectionLog
from siftr.storage.dismissed import DismissalLog


def _config(**overrides) -> Config:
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


def _paths(tmp_path: Path) -> StoragePaths:
    return StoragePaths(
        journal=tmp_path / "journal.jsonl",
        classification_cache=tmp_path / "classify_cache.jsonl",
        extraction_cache=tmp_path / "extraction_cache.jsonl",
        corrections=tmp_path / "corrections.jsonl",
        dismissals=tmp_path / "dismissed.jsonl",
    )


def _cache(tmp_path: Path) -> Path:
    return tmp_path / "classify_cache.jsonl"


def _record(path: Path) -> FileRecord:
    return FileRecord(
        path=path, size_bytes=1, modified_at=datetime.now(), extension=path.suffix.lower()
    )


# --- build_classifier: the resolver table ------------------------------------
#
# There is no nesting order to assert any more. What each strategy means,
# and when it applies, is route_for()'s job and is covered in test_route.py;
# all this function decides is which strategies have a resolver at all.


def test_rules_backend_registers_only_the_extension_rules(tmp_path: Path):
    classifier = build_classifier(_config(classifier_backend="rules"), _cache(tmp_path))

    assert isinstance(classifier, RoutingClassifier)
    assert set(classifier.resolvers) == {Strategy.EXTENSION}
    assert isinstance(classifier.resolvers[Strategy.EXTENSION], ExtensionResolver)


def test_rules_backend_never_registers_an_llm(tmp_path: Path):
    classifier = build_classifier(_config(classifier_backend="rules"), _cache(tmp_path))

    assert Strategy.TEXT_LLM not in classifier.resolvers
    assert Strategy.VISION_LLM not in classifier.resolvers


def test_custom_rules_register_their_own_strategy(tmp_path: Path):
    classifier = build_classifier(
        _config(classifier_backend="rules", custom_rules=[("*.zip", "Backups")]), _cache(tmp_path)
    )

    assert isinstance(classifier.resolvers[Strategy.CUSTOM_RULE], CustomRuleResolver)


def test_no_custom_rules_means_no_custom_rule_strategy(tmp_path: Path):
    classifier = build_classifier(_config(classifier_backend="rules", custom_rules=[]), _cache(tmp_path))

    assert Strategy.CUSTOM_RULE not in classifier.resolvers


def test_a_custom_rule_wins_over_the_hardcoded_extension_rule(tmp_path: Path):
    # backup.zip would normally go to Code/Archives via the extension rule -
    # a configured custom rule must override that
    classifier = build_classifier(
        _config(classifier_backend="rules", custom_rules=[("*.zip", "Backups")]), _cache(tmp_path)
    )

    suggestion = classifier.classify(
        _record(tmp_path / "backup.zip"), {"Backups": "zipped backups", "Code/Archives": "source archives"}
    )

    assert suggestion.category == "Backups"
    assert suggestion.route == Strategy.CUSTOM_RULE


def test_ollama_backend_registers_a_cached_llm_under_both_llm_strategies(tmp_path: Path):
    classifier = build_classifier(_config(classifier_backend="ollama"), _cache(tmp_path))

    assert isinstance(classifier.resolvers[Strategy.TEXT_LLM], CachingResolver)
    # one instance, not two: which of the two applies is the route's call,
    # not a reason to build (or warm a cache for) the resolver twice
    assert classifier.resolvers[Strategy.TEXT_LLM] is classifier.resolvers[Strategy.VISION_LLM]


def test_the_llm_resolver_is_wrapped_in_the_cache_not_the_other_way_around(tmp_path: Path):
    classifier = build_classifier(_config(classifier_backend="ollama"), _cache(tmp_path))

    caching = classifier.resolvers[Strategy.TEXT_LLM]
    assert isinstance(caching.inner, OllamaResolver)


def test_the_extension_rules_are_never_cached(tmp_path: Path):
    # rule answers are free; caching them would only add a lookup
    classifier = build_classifier(_config(classifier_backend="ollama"), _cache(tmp_path))

    assert isinstance(classifier.resolvers[Strategy.EXTENSION], ExtensionResolver)


# --- build_classifier: the behaviour the composition exists for --------------


def _never_called(*args, **kwargs):
    raise AssertionError("the LLM was consulted for a file a custom rule already covers")


def test_a_custom_rule_beats_the_vision_path(tmp_path: Path, monkeypatch):
    # The regression this exists for, stated as behaviour rather than
    # structure: with a vision_model configured, a configured rule for
    # IMG_*.jpg was skipped entirely and the file was sent to the LLM.
    classifier = build_classifier(
        _config(
            classifier_backend="ollama",
            classifier_vision_model="llava:7b",
            custom_rules=[("IMG_*.jpg", "Photos/Trips")],
        ),
        _cache(tmp_path),
    )
    monkeypatch.setattr(ollama_client, "classify_image", _never_called)
    monkeypatch.setattr(ollama_client, "classify_json", _never_called)

    image = tmp_path / "IMG_0001.jpg"
    image.write_bytes(b"\xff\xd8\xff")

    suggestion = classifier.classify(scanner.build_record(image), {"Photos/Trips": "trip photos"})

    assert suggestion.category == "Photos/Trips"
    assert suggestion.confidence == 1.0


def test_a_custom_rule_beats_a_peeked_archive(tmp_path: Path, monkeypatch):
    # Same thing for the other deferral layer: an archive whose listing was
    # successfully peeked still belongs to the user's rule first.
    classifier = build_classifier(
        _config(classifier_backend="ollama", custom_rules=[("release-*.zip", "Backups")]), _cache(tmp_path)
    )
    monkeypatch.setattr(ollama_client, "classify_json", _never_called)

    archive = tmp_path / "release-2026.zip"
    archive.write_bytes(b"PK\x05\x06" + b"\x00" * 18)  # an empty but valid zip
    record = scanner.build_record(archive)
    record.content_snippet = "Archive contains 3 files: 3 .py"  # as if extractor peeked it

    suggestion = classifier.classify(record, {"Backups": "zipped backups"})

    assert suggestion.category == "Backups"


# --- Session -----------------------------------------------------------------


def _session_over(tmp_path: Path, watch_dir: Path, **config_overrides) -> Session:
    return Session(
        _config(watch_dirs=[watch_dir], taxonomy={"Code/Archives": "zipped repos"}, **config_overrides),
        _paths(tmp_path),
    )


def test_scan_plans_each_watch_dir(tmp_path: Path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "project.zip").write_text("zip bytes")

    [result] = list(_session_over(tmp_path, watch_dir).scan())

    assert result.watch_dir == watch_dir
    assert [p.source.name for p in result.plan.proposals] == ["project.zip"]
    assert result.error is None


def test_scan_reports_a_missing_watch_dir_instead_of_looking_empty(tmp_path: Path):
    missing = tmp_path / "not-there"

    [result] = list(_session_over(tmp_path, missing).scan())

    assert result.plan is None
    assert "does not exist" in result.error


def test_scan_is_lazy_so_quitting_early_costs_no_classification(tmp_path: Path):
    # The CLI reviews and executes one directory at a time and can stop
    # early. Scanning the rest eagerly would spend minutes of LLM time on
    # directories the user never looks at.
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    (first / "a.zip").write_text("a")
    (second / "b.zip").write_text("b")
    session = Session(
        _config(watch_dirs=[first, second], taxonomy={"Code/Archives": "zipped repos"}), _paths(tmp_path)
    )

    scanned = []
    for result in session.scan():
        scanned.append(result.watch_dir)
        break  # exactly what the CLI does on [q]uit

    assert scanned == [first]


def test_scan_skips_previously_dismissed_files_and_says_how_many(tmp_path: Path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "project.zip").write_text("zip bytes")
    session = _session_over(tmp_path, watch_dir)
    [first] = list(session.scan())
    session.record_dismissal(first.plan.proposals[0])

    [again] = list(session.scan())

    assert again.plan.proposals == []
    assert again.skipped_rejected == 1


def test_include_rejected_reproposes_a_dismissed_file(tmp_path: Path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "project.zip").write_text("zip bytes")
    session = _session_over(tmp_path, watch_dir)
    [first] = list(session.scan())
    session.record_dismissal(first.plan.proposals[0])

    [again] = list(session.scan(include_rejected=True))

    assert len(again.plan.proposals) == 1


def test_show_all_includes_below_threshold_suggestions(tmp_path: Path):
    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "project.zip").write_text("zip bytes")
    session = _session_over(tmp_path, watch_dir, confidence_threshold=1.1)

    assert list(session.scan())[0].plan.proposals == []
    assert len(list(session.scan(show_all=True))[0].plan.proposals) == 1


def test_record_correction_logs_a_genuine_category_change(tmp_path: Path):
    session = Session(
        _config(taxonomy={"A": "a", "B": "b"}, watch_dirs=[tmp_path]), _paths(tmp_path)
    )
    proposal = Proposal(
        source=tmp_path / "f.pdf", destination=tmp_path / "A" / "f.pdf",
        category="A", reason="r", confidence=1.0,
    )
    proposal.edited_destination = tmp_path / "B" / "f.pdf"

    session.record_correction(proposal, tmp_path)

    [correction] = CorrectionLog(session.paths.corrections).all()
    assert (correction.original_category, correction.corrected_category) == ("A", "B")


def test_record_correction_ignores_a_same_category_rename(tmp_path: Path):
    session = Session(_config(taxonomy={"A": "a"}, watch_dirs=[tmp_path]), _paths(tmp_path))
    proposal = Proposal(
        source=tmp_path / "f.pdf", destination=tmp_path / "A" / "f.pdf",
        category="A", reason="r", confidence=1.0,
    )
    proposal.edited_destination = tmp_path / "A" / "renamed.pdf"

    session.record_correction(proposal, tmp_path)

    assert CorrectionLog(session.paths.corrections).all() == []


def test_record_dismissal_of_a_vanished_file_does_not_raise(tmp_path: Path):
    session = Session(_config(watch_dirs=[tmp_path]), _paths(tmp_path))
    proposal = Proposal(
        source=tmp_path / "never_existed.pdf", destination=tmp_path / "A" / "x.pdf",
        category="A", reason="r", confidence=1.0,
    )

    session.record_dismissal(proposal)  # must not raise

    assert DismissalLog(session.paths.dismissals).dismissed_keys() == set()


def test_reading_past_runs_works_without_a_config(tmp_path: Path):
    # You must always be able to reverse a batch you already ran, even if
    # you have since edited your taxonomy into something that won't load.
    session = Session(paths=_paths(tmp_path))

    assert session.batches() == []
    assert session.corrections_summary() == []


def test_scanning_without_a_config_is_a_clear_error(tmp_path: Path):
    session = Session(paths=_paths(tmp_path))

    with pytest.raises(ValueError, match="without a config"):
        list(session.scan())


# --- the two interfaces agree, because there is one implementation -----------


def test_cli_and_web_produce_the_same_plan_for_the_same_files(tmp_path: Path):
    """Both interfaces are supposed to behave identically. That used to be
    a matter of keeping two copies of the orchestration in step by hand,
    and they drifted. This asserts it directly."""
    from typer.testing import CliRunner
    from fastapi.testclient import TestClient

    import siftr.interfaces.cli as cli_module
    from siftr.interfaces.cli import app
    from siftr.interfaces.web import create_app

    watch_dir = tmp_path / "downloads"
    watch_dir.mkdir()
    (watch_dir / "project.zip").write_text("zip bytes")
    (watch_dir / "setup.exe").write_text("installer")
    (watch_dir / "notes.txt").write_text("nothing should match this")

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "watch_dirs": [str(watch_dir)],
                "ignore_patterns": [".*"],
                "taxonomy": {"Code/Archives": "zipped repos", "Installers": "installers"},
                "confidence_threshold": 0.6,
                "classifier": {"backend": "rules"},
            }
        )
    )

    # what the shared layer says
    session = Session(load_config(config_path), _paths(tmp_path / "session-store"))
    expected = sorted(
        (p.source.name, str(p.destination.relative_to(watch_dir)))
        for d in session.scan()
        for p in d.plan.proposals
    )
    assert expected  # the fixture is doing something

    # what the web says
    web_store = tmp_path / "web-store"
    client = TestClient(
        create_app(
            config_path=config_path,
            journal_path=web_store / "journal.jsonl",
            cache_path=web_store / "classify_cache.jsonl",
            extraction_cache_path=web_store / "extraction_cache.jsonl",
            corrections_path=web_store / "corrections.jsonl",
            dismissals_path=web_store / "dismissed.jsonl",
        ),
        headers={"x-siftr-client": "1"},
    )
    from_web = sorted(
        (Path(p["source"]).name, str(Path(p["destination"]).relative_to(watch_dir)))
        for p in client.post("/api/run").json()["proposals"]
    )

    # what the CLI says
    cli_store = tmp_path / "cli-store"
    for attr, name in (
        ("_DEFAULT_JOURNAL_PATH", "journal.jsonl"),
        ("_DEFAULT_CACHE_PATH", "classify_cache.jsonl"),
        ("_DEFAULT_EXTRACTION_CACHE_PATH", "extraction_cache.jsonl"),
        ("_DEFAULT_CORRECTIONS_PATH", "corrections.jsonl"),
        ("_DEFAULT_DISMISSALS_PATH", "dismissed.jsonl"),
    ):
        setattr(cli_module, attr, cli_store / name)
    output = CliRunner().invoke(app, ["run", "--config", str(config_path)], input="n\nn\n").output

    assert from_web == expected
    for source_name, destination in expected:
        assert source_name in output
        assert destination in output
