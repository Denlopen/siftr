"""Routing decided once, up front, as data.

These assertions used to be made indirectly, by wiring HybridClassifier
and DeferringClassifier around test doubles and observing which double got
called. The policy is now a value, so the tests say what they mean: given
this record and this config, these strategies apply, in this order.
"""

from datetime import datetime
from pathlib import Path

import pytest

from siftr.config import Config
from siftr.core.classifier import Route, Strategy, route_for
from siftr.models import FileRecord

TAXONOMY = {"Images/Photos": "photos", "Code/Archives": "zipped repos"}

_PEEKED_ZIP = "Archive contains 3 files: 3 .jpg. Sample names: a.jpg, b.jpg, c.jpg"


def _config(**overrides) -> Config:
    defaults = dict(
        watch_dirs=[Path("/watched")], ignore_patterns=[], taxonomy=dict(TAXONOMY), custom_rules=[],
        confidence_threshold=0.6, classifier_backend="rules", classifier_model="llama3.2",
        classifier_timeout_seconds=30.0, classifier_vision_model=None, classifier_max_concurrency=4,
        classifier_suggest_filenames_text=False, classifier_suggest_filenames_vision=False,
        classifier_flag_handwriting=False,
    )
    return Config(**{**defaults, **overrides})


def _record(name: str, **overrides) -> FileRecord:
    return FileRecord(
        path=Path("/watched") / name, size_bytes=100, modified_at=datetime.now(),
        extension=Path(name).suffix.lower(), **overrides,
    )


def _strategies(name: str, /, record_kwargs: dict | None = None, **config_overrides):
    return route_for(_record(name, **(record_kwargs or {})), _config(**config_overrides)).strategies


# --- the rules backend has only one strategy to offer ------------------------


def test_rules_backend_offers_only_the_extension_rules():
    assert _strategies("backup.zip") == (Strategy.EXTENSION,)


def test_rules_backend_still_offers_the_extension_rules_for_an_image():
    # nothing to defer *to* without an LLM, so the deferral must not fire
    assert _strategies("photo.jpg", classifier_vision_model="llava:7b") == (Strategy.EXTENSION,)


def test_rules_backend_still_offers_the_extension_rules_for_a_peeked_archive():
    assert _strategies("archive.zip", record_kwargs={"content_snippet": _PEEKED_ZIP}) == (
        Strategy.EXTENSION,
    )


# --- custom rules always come first ------------------------------------------


def test_custom_rules_lead_when_configured():
    assert _strategies("event.ics", custom_rules=[("*.ics", "Calendar")])[0] == Strategy.CUSTOM_RULE


def test_custom_rules_lead_even_when_the_extension_rules_are_skipped():
    # the regression this whole refactor exists for: a deferral must never
    # get in front of a rule the user wrote themselves
    strategies = _strategies(
        "IMG_0001.jpg",
        custom_rules=[("IMG_*.jpg", "Photos/Trips")],
        classifier_backend="ollama",
        classifier_vision_model="llava:7b",
    )

    assert strategies[0] == Strategy.CUSTOM_RULE
    assert Strategy.EXTENSION not in strategies  # deferred, as before
    assert strategies == (Strategy.CUSTOM_RULE, Strategy.VISION_LLM)


def test_no_custom_rules_means_the_strategy_is_absent():
    assert Strategy.CUSTOM_RULE not in _strategies("event.ics")


# --- when the extension rules are left out -----------------------------------


def test_an_image_skips_the_extension_rules_when_vision_is_configured():
    # ".jpg -> Images/Photos" is confident and context-blind; the pixels
    # know better, so the extension rules are simply not offered
    strategies = _strategies("photo.jpg", classifier_backend="ollama", classifier_vision_model="llava:7b")

    assert strategies == (Strategy.VISION_LLM,)


def test_an_image_keeps_the_extension_rules_when_no_vision_model_is_configured():
    strategies = _strategies("photo.jpg", classifier_backend="ollama")

    assert strategies == (Strategy.EXTENSION, Strategy.TEXT_LLM)


def test_a_peeked_archive_skips_the_extension_rules():
    # a zip full of photos is not source code, whatever the extension says
    strategies = _strategies(
        "archive.zip", record_kwargs={"content_snippet": _PEEKED_ZIP}, classifier_backend="ollama"
    )

    assert strategies == (Strategy.TEXT_LLM,)


def test_an_archive_without_a_peeked_snippet_keeps_the_extension_rules():
    strategies = _strategies("archive.zip", classifier_backend="ollama")

    assert strategies == (Strategy.EXTENSION, Strategy.TEXT_LLM)


def test_a_rar_keeps_the_extension_rules_even_with_a_snippet():
    # .rar is never peeked (no dependency for reading it), so a snippet on
    # one came from somewhere else and must not trigger the deferral
    strategies = _strategies(
        "archive.rar", record_kwargs={"content_snippet": _PEEKED_ZIP}, classifier_backend="ollama"
    )

    assert strategies == (Strategy.EXTENSION, Strategy.TEXT_LLM)


def test_an_ordinary_document_keeps_both_strategies():
    strategies = _strategies("statement.pdf", classifier_backend="ollama")

    assert strategies == (Strategy.EXTENSION, Strategy.TEXT_LLM)


# --- exactly one LLM strategy, chosen here and nowhere else ------------------


def test_a_scanned_pdf_routes_to_vision():
    strategies = _strategies(
        "scan.pdf",
        record_kwargs={"page_image": b"rendered page bytes"},
        classifier_backend="ollama",
        classifier_vision_model="llava:7b",
    )

    assert strategies == (Strategy.VISION_LLM,)


def test_a_pdf_with_real_text_routes_to_the_text_model_even_with_vision_configured():
    strategies = _strategies(
        "report.pdf",
        record_kwargs={"content_snippet": "some real pdf text"},
        classifier_backend="ollama",
        classifier_vision_model="llava:7b",
    )

    assert strategies == (Strategy.EXTENSION, Strategy.TEXT_LLM)


@pytest.mark.parametrize("name", ["photo.jpg", "scan.pdf", "statement.pdf", "backup.zip"])
def test_never_more_than_one_llm_strategy(name):
    strategies = _strategies(
        name,
        record_kwargs={"page_image": b"x"} if name == "scan.pdf" else None,
        classifier_backend="ollama",
        classifier_vision_model="llava:7b",
    )

    llm = [s for s in strategies if s in (Strategy.TEXT_LLM, Strategy.VISION_LLM)]
    assert len(llm) == 1


# --- rename and handwriting settle here too ----------------------------------


def test_wants_rename_follows_the_text_flag_on_the_text_path():
    route = route_for(
        _record("statement.pdf"),
        _config(classifier_backend="ollama", classifier_suggest_filenames_text=True),
    )

    assert route.wants_rename is True


def test_wants_rename_follows_the_vision_flag_on_the_vision_path():
    # the two flags are deliberately separate: reading pixels is less
    # reliable than reading real extracted text, so enabling one must not
    # enable the other
    config = _config(
        classifier_backend="ollama",
        classifier_vision_model="llava:7b",
        classifier_suggest_filenames_text=True,
    )

    assert route_for(_record("photo.jpg"), config).wants_rename is False


def test_source_code_is_never_offered_a_rename():
    route = route_for(
        _record("main.py"),
        _config(classifier_backend="ollama", classifier_suggest_filenames_text=True),
    )

    assert route.wants_rename is False


def test_handwriting_is_only_asked_about_on_the_vision_path():
    config = _config(classifier_backend="ollama", classifier_flag_handwriting=True)

    assert route_for(_record("statement.pdf"), config).flag_handwriting is False
    assert (
        route_for(
            _record("photo.jpg"), _config(**{**vars(config), "classifier_vision_model": "llava:7b"})
        ).flag_handwriting
        is True
    )


# --- the route is a value ----------------------------------------------------


def test_route_is_hashable_and_comparable():
    # it becomes part of a cache key, so it has to behave like data
    a = route_for(_record("statement.pdf"), _config(classifier_backend="ollama"))
    b = route_for(_record("invoice.pdf"), _config(classifier_backend="ollama"))

    assert a == b
    assert hash(a) == hash(b)
    assert isinstance(a, Route)


def test_route_for_does_no_io(tmp_path, monkeypatch):
    # pure by design: safe to call twice (once for a cache key, once to
    # classify) and safe to assert on directly
    def _explode(*args, **kwargs):
        raise AssertionError("route_for must not touch the filesystem")

    monkeypatch.setattr(Path, "exists", _explode)
    monkeypatch.setattr(Path, "read_bytes", _explode)

    route_for(_record("photo.jpg"), _config(classifier_backend="ollama", classifier_vision_model="llava:7b"))


def test_an_archive_is_never_offered_a_rename():
    # Not because the name is load-bearing, but because a file listing is
    # the only thing available to rename from, and it makes a worse name:
    # "project-src.zip" became "Archive README.zip" against a real model.
    route = route_for(
        _record("project-src.zip", content_snippet=_PEEKED_ZIP),
        _config(classifier_backend="ollama", classifier_suggest_filenames_text=True),
    )

    assert route.wants_rename is False


def test_an_ordinary_document_is_still_offered_a_rename():
    route = route_for(
        _record("a83f9c2e10.pdf", content_snippet="ACME CORPORATION INVOICE 4471"),
        _config(classifier_backend="ollama", classifier_suggest_filenames_text=True),
    )

    assert route.wants_rename is True
