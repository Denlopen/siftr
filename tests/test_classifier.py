from datetime import datetime
from pathlib import Path

import pytest

import siftr.core.classifier as classifier_module
from siftr.ai.ollama_client import OllamaError
from siftr.core.classifier import (
    ClassifierUnavailable,
    CustomRuleClassifier,
    DeferringClassifier,
    HybridClassifier,
    OllamaClassifier,
    RuleBasedClassifier,
    Suggestion,
    wants_content_aware_classification,
    wants_vision_classification,
)
from siftr.models import FileRecord

TAXONOMY = {
    "Documents/Invoices": "receipts, invoices, bills",
    "Documents/Contracts": "agreements, contracts, signed PDFs",
    "Images/Screenshots": "screenshots",
    "Images/Photos": "photos, camera images",
    "Code/Archives": "zipped repos, source archives",
    "Installers": "dmg, exe, pkg, AppImage installers",
}


def _record(name: str, **overrides) -> FileRecord:
    return FileRecord(
        path=Path("/watched") / name,
        size_bytes=100,
        modified_at=datetime.now(),
        extension=Path(name).suffix.lower(),
        **overrides,
    )


def test_archive_extension_matches_with_full_confidence():
    suggestion = RuleBasedClassifier().classify(_record("backup.zip"), TAXONOMY)

    assert suggestion.category == "Code/Archives"
    assert suggestion.destination_subpath == "Code/Archives/backup.zip"
    assert suggestion.confidence == 1.0


def test_installer_extension_matches():
    suggestion = RuleBasedClassifier().classify(_record("app.dmg"), TAXONOMY)

    assert suggestion.category == "Installers"


def test_plain_photo_goes_to_photos_not_screenshots():
    suggestion = RuleBasedClassifier().classify(_record("vacation.jpg"), TAXONOMY)

    assert suggestion.category == "Images/Photos"


def test_screenshot_filename_overrides_plain_image_rule():
    suggestion = RuleBasedClassifier().classify(
        _record("Screenshot 2026-08-21 at 10.00.00.png"), TAXONOMY
    )

    assert suggestion.category == "Images/Screenshots"


def test_ambiguous_extension_is_left_unsorted_at_zero_confidence():
    suggestion = RuleBasedClassifier().classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.category == "Unsorted"
    assert suggestion.confidence == 0.0


def test_unrecognized_extension_is_left_unsorted():
    suggestion = RuleBasedClassifier().classify(_record("notes.xyz"), TAXONOMY)

    assert suggestion.confidence == 0.0
    assert "no rule" in suggestion.reason


def test_matched_category_missing_from_taxonomy_is_unsorted():
    trimmed_taxonomy = {k: v for k, v in TAXONOMY.items() if k != "Code/Archives"}

    suggestion = RuleBasedClassifier().classify(_record("backup.zip"), trimmed_taxonomy)

    assert suggestion.category == "Unsorted"
    assert suggestion.confidence == 0.0
    assert "isn't in your configured taxonomy" in suggestion.reason


# --- CustomRuleClassifier (user-defined filename rules, ahead of the LLM) --


def test_matching_pattern_wins_with_full_confidence():
    classifier = CustomRuleClassifier([("*.ics", "Calendar")])

    suggestion = classifier.classify(_record("event.ics"), {"Calendar": "calendar files"})

    assert suggestion.category == "Calendar"
    assert suggestion.destination_subpath == "Calendar/event.ics"
    assert suggestion.confidence == 1.0
    assert "*.ics" in suggestion.reason


def test_no_matching_pattern_is_unsorted_at_zero_confidence():
    classifier = CustomRuleClassifier([("*.ics", "Calendar")])

    suggestion = classifier.classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.category == "Unsorted"
    assert suggestion.confidence == 0.0


def test_first_matching_rule_wins_when_more_than_one_matches():
    classifier = CustomRuleClassifier([("event*.ics", "Work Calendar"), ("*.ics", "Calendar")])

    suggestion = classifier.classify(_record("event_birthday.ics"), {"Work Calendar": "x", "Calendar": "y"})

    assert suggestion.category == "Work Calendar"


def test_custom_rule_matched_category_missing_from_taxonomy_is_unsorted():
    classifier = CustomRuleClassifier([("*.ics", "Calendar")])

    suggestion = classifier.classify(_record("event.ics"), TAXONOMY)  # "Calendar" not in TAXONOMY

    assert suggestion.category == "Unsorted"
    assert suggestion.confidence == 0.0
    assert "isn't in your configured taxonomy" in suggestion.reason


def test_no_rules_configured_is_unsorted():
    suggestion = CustomRuleClassifier([]).classify(_record("event.ics"), {"Calendar": "calendar files"})

    assert suggestion.confidence == 0.0


# --- OllamaClassifier (ollama_client.classify_json is stubbed - no real server) --


def _stub_classify_json(monkeypatch, result):
    """result: a dict to return, or an exception instance to raise (every
    call - see _stub_classify_json_sequence for a one-shot-then-recover
    stub used by the retry tests)."""

    def _fake(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _fake)


def _stub_classify_json_sequence(monkeypatch, *results):
    """Each call consumes the next item in results (a dict, or an exception
    instance to raise) - for testing the one-retry behavior specifically."""
    calls = {"count": 0}
    remaining = list(results)

    def _fake(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        calls["count"] += 1
        result = remaining.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _fake)
    return calls


def test_valid_ollama_response_is_turned_into_a_suggestion(monkeypatch):
    _stub_classify_json(
        monkeypatch,
        {"category": "Documents/Invoices", "confidence": 0.83, "reason": "looks like a receipt"},
    )

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.category == "Documents/Invoices"
    assert suggestion.confidence == 0.83
    assert suggestion.reason == "looks like a receipt"
    # destination is rebuilt from category + real filename, never taken from the model
    assert suggestion.destination_subpath == "Documents/Invoices/statement.pdf"


def test_ollama_cannot_control_the_destination_subpath(monkeypatch):
    _stub_classify_json(
        monkeypatch,
        {
            "category": "Documents/Invoices",
            "destination_subpath": "../../etc/passwd",
            "confidence": 0.9,
            "reason": "a hallucinating or prompt-injected model",
        },
    )

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.destination_subpath == "Documents/Invoices/statement.pdf"


def test_category_outside_the_taxonomy_is_unsorted(monkeypatch):
    _stub_classify_json(monkeypatch, {"category": "Made/Up/Folder", "confidence": 0.9, "reason": "..."})

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.category == "Unsorted"
    assert suggestion.confidence == 0.0
    assert "isn't in your configured taxonomy" in suggestion.reason


def test_out_of_range_confidence_is_unsorted(monkeypatch):
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 1.5, "reason": "..."})

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.category == "Unsorted"
    assert suggestion.confidence == 0.0


def test_non_dict_response_is_unsorted(monkeypatch):
    _stub_classify_json(monkeypatch, ["not", "an", "object"])

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.category == "Unsorted"
    assert suggestion.confidence == 0.0


def test_missing_required_fields_is_unsorted(monkeypatch):
    _stub_classify_json(monkeypatch, {"reason": "no category or confidence at all"})

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.category == "Unsorted"
    assert suggestion.confidence == 0.0


def test_ollama_error_is_never_raised_out_of_classify(monkeypatch):
    _stub_classify_json(monkeypatch, OllamaError("ollama is not running"))

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.category == "Unsorted"
    assert suggestion.confidence == 0.0
    assert "ollama is not running" in suggestion.reason
    assert suggestion.failed is True  # a genuine technical failure, not "nothing matched"


def test_a_non_matching_taxonomy_category_is_not_a_failure(monkeypatch):
    # confidence-0.0 "nothing fit" must never be reported the same way as a
    # real technical error - see test_ollama_error_is_never_raised_out_of_classify
    _stub_classify_json(monkeypatch, {"category": "Made/Up/Folder", "confidence": 0.9, "reason": "..."})

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.failed is False


def test_a_technical_failure_is_retried_once_before_giving_up(monkeypatch):
    calls = _stub_classify_json_sequence(monkeypatch, OllamaError("transient"), OllamaError("still failing"))

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert calls["count"] == 2
    assert suggestion.failed is True
    assert "still failing" in suggestion.reason  # the *last* error is the one reported


def test_a_transient_failure_that_recovers_on_retry_succeeds(monkeypatch):
    calls = _stub_classify_json_sequence(
        monkeypatch,
        OllamaError("transient"),
        {"category": "Documents/Invoices", "confidence": 0.9, "reason": "recovered on retry"},
    )

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert calls["count"] == 2
    assert suggestion.failed is False
    assert suggestion.category == "Documents/Invoices"
    assert suggestion.reason == "recovered on retry"


# --- check_ready() - the fail-fast check run() does before scanning -------


def test_rule_based_classifier_is_always_ready():
    RuleBasedClassifier().check_ready()  # must not raise - no external dependency


def test_ollama_classifier_check_ready_is_silent_when_the_model_is_available(monkeypatch):
    monkeypatch.setattr(
        classifier_module.ollama_client, "ensure_model_available", lambda model, timeout_seconds=None: None
    )

    OllamaClassifier("llama3.2").check_ready()  # must not raise


def test_ollama_classifier_check_ready_raises_classifier_unavailable(monkeypatch):
    def _boom(model, timeout_seconds=None):
        raise OllamaError(f"ollama model {model!r} isn't available")

    monkeypatch.setattr(classifier_module.ollama_client, "ensure_model_available", _boom)

    with pytest.raises(ClassifierUnavailable, match="llama3.2"):
        OllamaClassifier("llama3.2").check_ready()


def test_ollama_classifier_defaults_to_the_standard_timeout():
    assert OllamaClassifier("llama3.2").timeout_seconds == classifier_module.DEFAULT_TIMEOUT_SECONDS


def test_ollama_classifier_passes_its_configured_timeout_to_classify_json(monkeypatch):
    seen_timeouts = []

    def _fake(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        seen_timeouts.append(timeout_seconds)
        return {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test"}

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _fake)

    OllamaClassifier("llama3.2", timeout_seconds=5).classify(_record("statement.pdf"), TAXONOMY)

    assert seen_timeouts == [5]


def test_ollama_classifier_passes_its_configured_timeout_to_check_ready(monkeypatch):
    seen_timeouts = []

    def _fake(model, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        seen_timeouts.append(timeout_seconds)

    monkeypatch.setattr(classifier_module.ollama_client, "ensure_model_available", _fake)

    OllamaClassifier("llama3.2", timeout_seconds=5).check_ready()

    assert seen_timeouts == [5]


# --- vision path (scanned/text-less PDF -> page_image, if vision_model set) --


def _stub_classify_image(monkeypatch, result):
    """result: a dict to return, or an exception instance to raise."""

    def _fake(model, prompt, image_bytes, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(classifier_module.ollama_client, "classify_image", _fake)


def test_scanned_pdf_with_vision_model_configured_uses_the_image_path(monkeypatch):
    _stub_classify_image(
        monkeypatch, {"category": "Documents/Invoices", "confidence": 0.85, "reason": "the image shows a receipt"}
    )

    record = _record("receipt.pdf", content_snippet=None, page_image=b"\xff\xd8fakejpeg")
    suggestion = OllamaClassifier("llama3.2", vision_model="llama3.2-vision").classify(record, TAXONOMY)

    assert suggestion.category == "Documents/Invoices"
    assert suggestion.confidence == pytest.approx(0.85 * classifier_module._VISION_CONFIDENCE_DISCOUNT)
    assert suggestion.reason == "the image shows a receipt"
    assert suggestion.destination_subpath == "Documents/Invoices/receipt.pdf"


def test_scanned_pdf_without_a_configured_vision_model_falls_back_to_text_path(monkeypatch):
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 0.5, "reason": "filename only"})
    _stub_classify_image(monkeypatch, AssertionError("classify_image should never be called"))

    record = _record("receipt.pdf", content_snippet=None, page_image=b"\xff\xd8fakejpeg")
    suggestion = OllamaClassifier("llama3.2", vision_model=None).classify(record, TAXONOMY)

    assert suggestion.category == "Documents/Invoices"
    assert suggestion.reason == "filename only"


def test_a_content_snippet_takes_priority_over_page_image(monkeypatch):
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 0.9, "reason": "text snippet"})
    _stub_classify_image(monkeypatch, AssertionError("classify_image should never be called"))

    record = _record("invoice.pdf", content_snippet="Invoice #123", page_image=b"\xff\xd8fakejpeg")
    suggestion = OllamaClassifier("llama3.2", vision_model="llama3.2-vision").classify(record, TAXONOMY)

    assert suggestion.reason == "text snippet"


def test_vision_path_validates_category_the_same_way_as_the_text_path(monkeypatch):
    _stub_classify_image(monkeypatch, {"category": "Made/Up/Folder", "confidence": 0.9, "reason": "..."})

    record = _record("receipt.pdf", content_snippet=None, page_image=b"\xff\xd8fakejpeg")
    suggestion = OllamaClassifier("llama3.2", vision_model="llama3.2-vision").classify(record, TAXONOMY)

    assert suggestion.category == "Unsorted"
    assert "isn't in your configured taxonomy" in suggestion.reason


def test_vision_ollama_error_is_never_raised_out_of_classify(monkeypatch):
    _stub_classify_image(monkeypatch, OllamaError("vision model not pulled"))

    record = _record("receipt.pdf", content_snippet=None, page_image=b"\xff\xd8fakejpeg")
    suggestion = OllamaClassifier("llama3.2", vision_model="llama3.2-vision").classify(record, TAXONOMY)

    assert suggestion.category == "Unsorted"
    assert "vision model not pulled" in suggestion.reason
    assert suggestion.failed is True


def test_check_ready_also_verifies_the_vision_model_when_configured(monkeypatch):
    checked_models = []

    def _fake(model, timeout_seconds=None):
        checked_models.append(model)

    monkeypatch.setattr(classifier_module.ollama_client, "ensure_model_available", _fake)

    OllamaClassifier("llama3.2", vision_model="llama3.2-vision").check_ready()

    assert checked_models == ["llama3.2", "llama3.2-vision"]


def test_check_ready_skips_the_vision_check_when_no_vision_model_is_configured(monkeypatch):
    checked_models = []

    def _fake(model, timeout_seconds=None):
        checked_models.append(model)

    monkeypatch.setattr(classifier_module.ollama_client, "ensure_model_available", _fake)

    OllamaClassifier("llama3.2").check_ready()

    assert checked_models == ["llama3.2"]


# --- image files always go to vision (never the text path) when configured --


def _image_record(tmp_path, name="photo.jpg", content=b"\xff\xd8fakejpegbytes"):
    path = tmp_path / name
    path.write_bytes(content)
    return FileRecord(path=path, size_bytes=len(content), modified_at=datetime.now(), extension=Path(name).suffix.lower())


def test_image_file_with_vision_model_always_uses_vision(monkeypatch, tmp_path):
    _stub_classify_json(monkeypatch, AssertionError("text path should never be used for an image file when vision_model is set"))
    _stub_classify_image(monkeypatch, {"category": "Images/Screenshots", "confidence": 0.9, "reason": "the image shows a UI screenshot"})

    suggestion = OllamaClassifier("llama3.2", vision_model="moondream").classify(_image_record(tmp_path), TAXONOMY)

    assert suggestion.category == "Images/Screenshots"
    assert suggestion.confidence == pytest.approx(0.9 * classifier_module._VISION_CONFIDENCE_DISCOUNT)
    assert suggestion.reason == "the image shows a UI screenshot"


def test_vision_result_is_used_even_when_it_agrees_with_what_text_would_have_said(monkeypatch, tmp_path):
    # confidence-gating (only escalate when text looks unsure) was tried and
    # dropped - a model can be confidently wrong from a filename alone, so
    # vision must always run for image files, not just on a hedge
    _stub_classify_json(monkeypatch, AssertionError("text path should never be called for an image file"))
    _stub_classify_image(monkeypatch, {"category": "Images/Photos", "confidence": 1.0, "reason": "a real camera photo"})

    suggestion = OllamaClassifier("llama3.2", vision_model="moondream").classify(_image_record(tmp_path), TAXONOMY)

    assert suggestion.category == "Images/Photos"
    assert suggestion.confidence == pytest.approx(1.0 * classifier_module._VISION_CONFIDENCE_DISCOUNT)


# --- vision confidence discount (a vision guess is trusted less than text) --


def test_vision_confidence_is_discounted_before_comparison_to_a_threshold(monkeypatch, tmp_path):
    _stub_classify_image(monkeypatch, {"category": "Images/Photos", "confidence": 1.0, "reason": "test"})

    suggestion = OllamaClassifier("llama3.2", vision_model="llava:7b").classify(_image_record(tmp_path), TAXONOMY)

    assert suggestion.confidence < 1.0
    assert suggestion.confidence == pytest.approx(classifier_module._VISION_CONFIDENCE_DISCOUNT)


def test_text_path_confidence_is_never_discounted(monkeypatch):
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 1.0, "reason": "test"})

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.confidence == 1.0  # the text path never goes through _discount_vision_confidence


def test_a_failed_or_unmatched_vision_result_is_not_discounted_below_zero(monkeypatch):
    _stub_classify_image(monkeypatch, {"category": "Made/Up/Folder", "confidence": 0.9, "reason": "..."})

    record = _record("receipt.pdf", content_snippet=None, page_image=b"\xff\xd8fakejpeg")
    suggestion = OllamaClassifier("llama3.2", vision_model="llama3.2-vision").classify(record, TAXONOMY)

    assert suggestion.confidence == 0.0  # already 0.0 from the taxonomy-membership check - discounting a 0 stays 0


def test_handwriting_review_confidence_is_not_discounted(monkeypatch, tmp_path):
    # _flag_for_handwriting_review's own confidence=1.0 is a claim about the
    # routing decision, not the (already-discounted, already-distrusted)
    # category guess it's overriding - the discount must never leak into it
    _stub_classify_image(
        monkeypatch,
        {"category": "Images/Photos", "confidence": 1.0, "reason": "test", "contains_handwriting": True},
    )

    record = _image_record(tmp_path, name="note.jpg")
    suggestion = OllamaClassifier("llama3.2", vision_model="llava:7b", flag_handwriting=True).classify(record, TAXONOMY)

    assert suggestion.confidence == 1.0


def test_image_file_without_a_vision_model_uses_the_text_path(monkeypatch, tmp_path):
    _stub_classify_json(monkeypatch, {"category": "Images/Photos", "confidence": 0.8, "reason": "filename guess"})

    suggestion = OllamaClassifier("llama3.2", vision_model=None).classify(_image_record(tmp_path), TAXONOMY)

    assert suggestion.reason == "filename guess"


def test_non_image_file_with_vision_model_still_uses_the_text_path(monkeypatch):
    # a .pdf WITH a real text snippet - not the scanned-PDF path, and not an
    # image extension, so it must never be routed to vision
    record = _record("report.pdf", content_snippet="some real pdf text")
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 0.8, "reason": "text guess"})
    _stub_classify_image(monkeypatch, AssertionError("vision should never be called for a non-image extension"))

    suggestion = OllamaClassifier("llama3.2", vision_model="moondream").classify(record, TAXONOMY)

    assert suggestion.reason == "text guess"


def test_image_file_that_cannot_be_read_falls_back_to_the_text_path(monkeypatch):
    record = _record("ghost.jpg")  # path under /watched - doesn't exist on disk
    _stub_classify_json(monkeypatch, {"category": "Images/Photos", "confidence": 0.8, "reason": "text fallback"})
    _stub_classify_image(monkeypatch, AssertionError("vision should never be called if the file can't be read"))

    suggestion = OllamaClassifier("llama3.2", vision_model="moondream").classify(record, TAXONOMY)

    assert suggestion.reason == "text fallback"


# --- HybridClassifier (fast classifier first, fallback only on a miss) ----


class _FixedClassifier:
    """A stand-in Classifier that always returns the same Suggestion, and
    fails the test if classify() is called when it shouldn't be."""

    def __init__(self, suggestion: Suggestion | None = None, should_not_be_called: bool = False):
        self.suggestion = suggestion
        self.should_not_be_called = should_not_be_called
        self.calls = 0
        self.ready_checked = False

    def classify(self, record, taxonomy):
        self.calls += 1
        if self.should_not_be_called:
            raise AssertionError("this classifier should never have been called")
        return self.suggestion

    def check_ready(self):
        self.ready_checked = True


def test_confident_fast_result_skips_the_fallback():
    fast = _FixedClassifier(Suggestion(category="Code/Archives", destination_subpath="Code/Archives/x.zip", confidence=1.0, reason="rule matched"))
    fallback = _FixedClassifier(should_not_be_called=True)

    suggestion = HybridClassifier(fast, fallback).classify(_record("x.zip"), TAXONOMY)

    assert suggestion.category == "Code/Archives"
    assert fallback.calls == 0


def test_zero_confidence_fast_result_falls_through_to_the_fallback():
    fast = _FixedClassifier(Suggestion(category="Unsorted", destination_subpath="", confidence=0.0, reason="no rule"))
    fallback = _FixedClassifier(Suggestion(category="Documents/Invoices", destination_subpath="Documents/Invoices/x.pdf", confidence=0.9, reason="llm answer"))

    suggestion = HybridClassifier(fast, fallback).classify(_record("x.pdf"), TAXONOMY)

    assert suggestion.reason == "llm answer"
    assert fallback.calls == 1


def test_check_ready_checks_both_the_fast_and_fallback_classifiers():
    fast = _FixedClassifier()
    fallback = _FixedClassifier()

    HybridClassifier(fast, fallback).check_ready()

    assert fast.ready_checked is True
    assert fallback.ready_checked is True


def test_real_rule_based_classifier_as_the_fast_path(monkeypatch):
    # an unambiguous extension never reaches the fallback at all
    fallback = _FixedClassifier(should_not_be_called=True)

    suggestion = HybridClassifier(RuleBasedClassifier(), fallback).classify(_record("backup.zip"), TAXONOMY)

    assert suggestion.category == "Code/Archives"
    assert fallback.calls == 0


def test_real_rule_based_classifier_falls_through_for_an_ambiguous_extension():
    # .pdf has no rule - RuleBasedClassifier itself returns confidence 0.0
    fallback = _FixedClassifier(Suggestion(category="Documents/Invoices", destination_subpath="Documents/Invoices/x.pdf", confidence=0.9, reason="llm answer"))

    suggestion = HybridClassifier(RuleBasedClassifier(), fallback).classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.reason == "llm answer"
    assert fallback.calls == 1


# --- DeferringClassifier: vision predicate (so vision actually gets a chance to run) --


def _vision_predicate(vision_model):
    return lambda record: wants_vision_classification(record, vision_model)


def test_defers_to_the_fallback_for_a_record_that_wants_vision():
    # this is the whole point: without DeferringClassifier in front of it,
    # RuleBasedClassifier would confidently claim any .jpg on its own
    # (extension -> Images/Photos, confidence 1.0), and the fallback -
    # where the vision model actually lives - would never even be asked
    fast = _FixedClassifier(Suggestion(category="Images/Photos", destination_subpath="Images/Photos/x.jpg", confidence=1.0, reason="rule matched"))
    fallback = _FixedClassifier(Suggestion(category="Images/Photos", destination_subpath="Images/Photos/x.jpg", confidence=0.9, reason="vision answer"))

    deferring = DeferringClassifier(fast, _vision_predicate("llava:7b"))
    suggestion = HybridClassifier(deferring, fallback).classify(_record("photo.jpg"), TAXONOMY)

    assert suggestion.reason == "vision answer"
    assert fast.calls == 0


def test_does_not_defer_for_a_record_that_would_not_use_vision():
    # a .zip is never vision-eligible - the fast rule-based answer should
    # still win exactly as it did before this wrapper existed
    fast = _FixedClassifier(Suggestion(category="Code/Archives", destination_subpath="Code/Archives/x.zip", confidence=1.0, reason="rule matched"))
    fallback = _FixedClassifier(should_not_be_called=True)

    deferring = DeferringClassifier(fast, _vision_predicate("llava:7b"))
    suggestion = HybridClassifier(deferring, fallback).classify(_record("x.zip"), TAXONOMY)

    assert suggestion.reason == "rule matched"


def test_does_not_defer_when_no_vision_model_is_configured():
    fast = _FixedClassifier(Suggestion(category="Images/Photos", destination_subpath="Images/Photos/x.jpg", confidence=1.0, reason="rule matched"))
    fallback = _FixedClassifier(should_not_be_called=True)

    deferring = DeferringClassifier(fast, _vision_predicate(None))
    suggestion = HybridClassifier(deferring, fallback).classify(_record("photo.jpg"), TAXONOMY)

    assert suggestion.reason == "rule matched"


def test_check_ready_delegates_through_deferring_classifier():
    fast = _FixedClassifier()

    DeferringClassifier(fast, _vision_predicate("llava:7b")).check_ready()

    assert fast.ready_checked is True


def test_real_rule_based_classifier_wrapped_in_vision_deferring_still_handles_non_image_files():
    # end-to-end with the real RuleBasedClassifier, not just the test double
    fallback = _FixedClassifier(should_not_be_called=True)

    deferring = DeferringClassifier(RuleBasedClassifier(), _vision_predicate("llava:7b"))
    suggestion = HybridClassifier(deferring, fallback).classify(_record("backup.zip"), TAXONOMY)

    assert suggestion.category == "Code/Archives"


def test_real_rule_based_classifier_wrapped_in_vision_deferring_defers_a_real_image_file():
    fallback = _FixedClassifier(Suggestion(category="Images/Photos", destination_subpath="Images/Photos/x.jpg", confidence=0.9, reason="vision answer"))

    deferring = DeferringClassifier(RuleBasedClassifier(), _vision_predicate("llava:7b"))
    suggestion = HybridClassifier(deferring, fallback).classify(_record("photo.jpg"), TAXONOMY)

    assert suggestion.reason == "vision answer"


# --- wants_content_aware_classification / DeferringClassifier: archive predicate --


def test_wants_content_aware_classification_true_for_a_peeked_zip():
    record = _record("archive.zip", content_snippet="Archive contains 3 files: 3 .jpg. Sample names: a.jpg, b.jpg, c.jpg")

    assert classifier_module.wants_content_aware_classification(record) is True


def test_wants_content_aware_classification_false_without_a_peeked_snippet():
    # e.g. a corrupted zip, or a .rar/.7z that was never peeked at all
    assert classifier_module.wants_content_aware_classification(_record("archive.zip")) is False
    assert classifier_module.wants_content_aware_classification(_record("archive.rar", content_snippet="anything")) is False


def test_wants_content_aware_classification_false_for_non_archive_extensions():
    record = _record("statement.pdf", content_snippet="Invoice #123")

    assert classifier_module.wants_content_aware_classification(record) is False


def test_archive_content_deferring_classifier_defers_a_peeked_archive():
    fast = _FixedClassifier(should_not_be_called=True)
    fallback = _FixedClassifier(Suggestion(category="Images/Photos", destination_subpath="Images/Photos/x.zip", confidence=0.9, reason="content-aware answer"))
    record = _record("photos.zip", content_snippet="Archive contains 3 files: 3 .jpg. Sample names: a.jpg, b.jpg, c.jpg")

    deferring = DeferringClassifier(fast, wants_content_aware_classification)
    suggestion = HybridClassifier(deferring, fallback).classify(record, TAXONOMY)

    assert suggestion.reason == "content-aware answer"
    assert fast.calls == 0


def test_archive_content_deferring_classifier_does_not_defer_without_a_snippet():
    fast = _FixedClassifier(Suggestion(category="Code/Archives", destination_subpath="Code/Archives/x.zip", confidence=1.0, reason="rule matched"))
    fallback = _FixedClassifier(should_not_be_called=True)

    deferring = DeferringClassifier(fast, wants_content_aware_classification)
    suggestion = HybridClassifier(deferring, fallback).classify(_record("archive.zip"), TAXONOMY)

    assert suggestion.reason == "rule matched"


def test_archive_content_deferring_classifier_never_defers_non_archives():
    fast = _FixedClassifier(Suggestion(category="Documents/Invoices", destination_subpath="Documents/Invoices/x.pdf", confidence=0.9, reason="rule matched"))
    fallback = _FixedClassifier(should_not_be_called=True)
    record = _record("statement.pdf", content_snippet="Invoice #123")

    deferring = DeferringClassifier(fast, wants_content_aware_classification)
    suggestion = HybridClassifier(deferring, fallback).classify(record, TAXONOMY)

    assert suggestion.reason == "rule matched"


def test_archive_content_deferring_classifier_passes_disambiguation_through():
    inner = _FixedDisambiguator(("Draft", "Final"))

    result = DeferringClassifier(inner, wants_content_aware_classification).disambiguate_filenames(_record("a.zip"), _record("b.zip"))

    assert result == ("Draft", "Final")


def test_real_rule_based_classifier_wrapped_in_archive_deferring_still_handles_non_archives():
    fallback = _FixedClassifier(should_not_be_called=True)

    deferring = DeferringClassifier(RuleBasedClassifier(), wants_content_aware_classification)
    suggestion = HybridClassifier(deferring, fallback).classify(_record("app.dmg"), TAXONOMY)

    assert suggestion.category == "Installers"


def test_real_rule_based_classifier_wrapped_in_archive_deferring_defers_a_peeked_zip():
    fallback = _FixedClassifier(Suggestion(category="Images/Photos", destination_subpath="Images/Photos/x.zip", confidence=0.9, reason="content-aware answer"))
    record = _record("photos.zip", content_snippet="Archive contains 3 files: 3 .jpg. Sample names: a.jpg, b.jpg, c.jpg")

    deferring = DeferringClassifier(RuleBasedClassifier(), wants_content_aware_classification)
    suggestion = HybridClassifier(deferring, fallback).classify(record, TAXONOMY)

    assert suggestion.reason == "content-aware answer"


def test_rar_is_never_deferred_even_with_a_snippet():
    # can't happen in practice (extractor.py never peeks .rar), but the
    # predicate itself should still be extension-strict, not just
    # "any archive-like file with a snippet somehow attached"
    fast = _FixedClassifier(Suggestion(category="Code/Archives", destination_subpath="Code/Archives/x.rar", confidence=1.0, reason="rule matched"))
    fallback = _FixedClassifier(should_not_be_called=True)
    record = _record("archive.rar", content_snippet="Archive contains 3 files: 3 .jpg. Sample names: a.jpg, b.jpg, c.jpg")

    deferring = DeferringClassifier(fast, wants_content_aware_classification)
    suggestion = HybridClassifier(deferring, fallback).classify(record, TAXONOMY)

    assert suggestion.reason == "rule matched"


# --- suggest_filenames (opt-in, excludes source code, always sanitized) ---


def test_wants_filename_suggestion_true_for_an_eligible_extension():
    assert classifier_module.wants_filename_suggestion(_record("statement.pdf"), suggest_filenames=True) is True


def test_wants_filename_suggestion_false_when_disabled():
    assert classifier_module.wants_filename_suggestion(_record("statement.pdf"), suggest_filenames=False) is False


def test_wants_filename_suggestion_false_for_source_code():
    for name in ("Course.java", "script.py", "notebook.ipynb", "app.sh"):
        assert classifier_module.wants_filename_suggestion(_record(name), suggest_filenames=True) is False


def test_disabled_by_default_never_asks_for_or_uses_a_suggested_filename(monkeypatch):
    seen_prompts = []

    def _fake(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        seen_prompts.append(prompt)
        return {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test", "suggested_filename": "Better Name"}

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _fake)

    suggestion = OllamaClassifier("llama3.2").classify(_record("statement.pdf"), TAXONOMY)

    assert "suggested_filename" not in seen_prompts[0]
    assert suggestion.suggested_filename is None
    assert suggestion.destination_subpath == "Documents/Invoices/statement.pdf"  # kept the original name


def test_enabled_for_an_eligible_file_uses_the_suggested_filename(monkeypatch):
    seen_prompts = []

    def _fake(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        seen_prompts.append(prompt)
        return {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test", "suggested_filename": "Acme Invoice 4471"}

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _fake)

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_text=True).classify(_record("statement.pdf"), TAXONOMY)

    assert "suggested_filename" in seen_prompts[0]
    assert suggestion.suggested_filename == "Acme Invoice 4471"
    assert suggestion.destination_subpath == "Documents/Invoices/Acme Invoice 4471.pdf"  # extension preserved


def test_enabled_but_source_code_never_gets_asked_or_renamed(monkeypatch):
    seen_prompts = []

    def _fake(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        seen_prompts.append(prompt)
        # even if the model volunteers one anyway, it must be ignored
        return {"category": "Code/Archives", "confidence": 0.9, "reason": "test", "suggested_filename": "renamed"}

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _fake)

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_text=True).classify(_record("Course.java"), TAXONOMY)

    assert "suggested_filename" not in seen_prompts[0]
    assert suggestion.suggested_filename is None
    assert suggestion.destination_subpath == "Code/Archives/Course.java"


def test_model_declining_to_suggest_a_name_keeps_the_original(monkeypatch):
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test", "suggested_filename": None})

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_text=True).classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.suggested_filename is None
    assert suggestion.destination_subpath == "Documents/Invoices/statement.pdf"


def test_a_suggested_filename_with_a_path_separator_is_rejected(monkeypatch):
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test", "suggested_filename": "../../etc/passwd"})

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_text=True).classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.suggested_filename is None
    assert suggestion.destination_subpath == "Documents/Invoices/statement.pdf"
    assert suggestion.category == "Documents/Invoices"  # a bad filename doesn't sink the rest of the suggestion


def test_a_suggestion_that_just_decorates_the_original_hash_is_rejected(monkeypatch):
    # observed in practice against the real model: it prepended a generic
    # label but kept the meaningless original ID intact
    _stub_classify_json(monkeypatch, {"category": "Images/Photos", "confidence": 0.8, "reason": "test", "suggested_filename": "Personal_Document_1752159791583"})

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_text=True).classify(_record("1752159791583.jpg"), TAXONOMY)

    assert suggestion.suggested_filename is None
    assert suggestion.destination_subpath == "Images/Photos/1752159791583.jpg"


def test_reuse_is_still_caught_when_the_model_drops_a_separator(monkeypatch):
    # observed in practice: original stem "_20260525_035904" (leading "_")
    # became "20260525_035904" (no leading "_") inside the suggestion - not
    # an exact substring of the original stem anymore, but still clearly
    # the same embedded timestamp/ID, not an actual new name
    _stub_classify_json(monkeypatch, {"category": "Images/Photos", "confidence": 0.9, "reason": "test", "suggested_filename": "Math Problem - 20260525_035904"})

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_text=True).classify(_record("_20260525_035904.JPG"), TAXONOMY)

    assert suggestion.suggested_filename is None


def test_a_genuinely_new_name_that_happens_to_share_a_short_original_stem_is_accepted(monkeypatch):
    # the reuse check is length-gated specifically so this doesn't
    # false-positive - "34" is far too short/common to treat as evidence of
    # a lazy rename
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test", "suggested_filename": "Insurance Case Review 34"})

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_text=True).classify(_record("34.pdf"), TAXONOMY)

    assert suggestion.suggested_filename == "Insurance Case Review 34"


def test_an_empty_suggested_filename_is_rejected(monkeypatch):
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test", "suggested_filename": "   "})

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_text=True).classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.suggested_filename is None


def test_an_overly_long_suggested_filename_is_rejected(monkeypatch):
    _stub_classify_json(monkeypatch, {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test", "suggested_filename": "x" * 200})

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_text=True).classify(_record("statement.pdf"), TAXONOMY)

    assert suggestion.suggested_filename is None


def test_vision_path_also_respects_suggest_filenames_vision(monkeypatch, tmp_path):
    _stub_classify_image(monkeypatch, {"category": "Images/Photos", "confidence": 0.9, "reason": "test", "suggested_filename": "Beach Sunset"})

    record = _image_record(tmp_path)
    suggestion = OllamaClassifier("llama3.2", vision_model="llava:7b", suggest_filenames_vision=True).classify(record, TAXONOMY)

    assert suggestion.suggested_filename == "Beach Sunset"
    assert suggestion.destination_subpath == "Images/Photos/Beach Sunset.jpg"


def test_vision_path_ignores_suggest_filenames_text(monkeypatch, tmp_path):
    # the text flag must not leak into the vision path - a user enabling
    # text renaming alone should never get vision-derived renames too
    _stub_classify_image(monkeypatch, {"category": "Images/Photos", "confidence": 0.9, "reason": "test", "suggested_filename": "Beach Sunset"})

    record = _image_record(tmp_path)
    suggestion = OllamaClassifier("llama3.2", vision_model="llava:7b", suggest_filenames_text=True).classify(record, TAXONOMY)

    assert suggestion.suggested_filename is None


def test_text_path_ignores_suggest_filenames_vision(monkeypatch):
    # and the reverse - vision-only enablement must not affect the text path
    seen_prompts = []

    def _fake(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        seen_prompts.append(prompt)
        return {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test", "suggested_filename": "Acme Invoice 4471"}

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _fake)

    suggestion = OllamaClassifier("llama3.2", suggest_filenames_vision=True).classify(_record("statement.pdf"), TAXONOMY)

    assert "suggested_filename" not in seen_prompts[0]
    assert suggestion.suggested_filename is None


# --- flag_handwriting (vision-only, opt-in, routes to a fixed review folder) --


def test_handwriting_not_requested_by_default(monkeypatch, tmp_path):
    seen_prompts = []

    def _fake(model, prompt, image_bytes, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        seen_prompts.append(prompt)
        return {"category": "Images/Photos", "confidence": 0.9, "reason": "test", "contains_handwriting": True}

    monkeypatch.setattr(classifier_module.ollama_client, "classify_image", _fake)

    suggestion = OllamaClassifier("llama3.2", vision_model="llava:7b").classify(_image_record(tmp_path), TAXONOMY)

    assert "contains_handwriting" not in seen_prompts[0]
    # even though the model volunteered a handwriting flag anyway, it must be ignored
    assert suggestion.category == "Images/Photos"


def test_handwriting_flag_routes_to_the_review_folder_instead_of_the_normal_category(monkeypatch, tmp_path):
    _stub_classify_image(
        monkeypatch,
        {"category": "Images/Photos", "confidence": 0.85, "reason": "a handwritten note", "contains_handwriting": True},
    )

    record = _image_record(tmp_path, name="note.jpg")
    suggestion = OllamaClassifier("llama3.2", vision_model="llava:7b", flag_handwriting=True).classify(record, TAXONOMY)

    assert suggestion.category == "Needs Review/Handwriting"
    assert suggestion.destination_subpath == "Needs Review/Handwriting/note.jpg"
    assert suggestion.confidence == 1.0  # certainty about needing review, not about the (discarded) category guess
    assert suggestion.suggested_filename is None


def test_handwriting_flag_enabled_but_not_detected_uses_the_normal_category(monkeypatch, tmp_path):
    _stub_classify_image(
        monkeypatch,
        {"category": "Images/Photos", "confidence": 0.9, "reason": "a printed photo", "contains_handwriting": False},
    )

    suggestion = OllamaClassifier("llama3.2", vision_model="llava:7b", flag_handwriting=True).classify(
        _image_record(tmp_path), TAXONOMY
    )

    assert suggestion.category == "Images/Photos"


def test_handwriting_flag_overrides_even_a_requested_rename(monkeypatch, tmp_path):
    # the handwriting-derived rename is exactly the least reliable thing
    # this classifier can produce - it must never survive the override
    _stub_classify_image(
        monkeypatch,
        {
            "category": "Images/Photos",
            "confidence": 0.8,
            "reason": "test",
            "suggested_filename": "Grocery List",
            "contains_handwriting": True,
        },
    )

    record = _image_record(tmp_path, name="note.jpg")
    suggestion = OllamaClassifier(
        "llama3.2", vision_model="llava:7b", suggest_filenames_vision=True, flag_handwriting=True
    ).classify(record, TAXONOMY)

    assert suggestion.suggested_filename is None
    assert suggestion.destination_subpath == "Needs Review/Handwriting/note.jpg"


def test_non_boolean_contains_handwriting_is_treated_as_false(monkeypatch, tmp_path):
    _stub_classify_image(
        monkeypatch,
        {"category": "Images/Photos", "confidence": 0.9, "reason": "test", "contains_handwriting": "yes"},
    )

    suggestion = OllamaClassifier("llama3.2", vision_model="llava:7b", flag_handwriting=True).classify(
        _image_record(tmp_path), TAXONOMY
    )

    assert suggestion.category == "Images/Photos"


def test_text_path_never_asks_about_or_acts_on_handwriting(monkeypatch):
    # flag_handwriting is vision-only - a .pdf with real extracted text
    # never goes through the vision model at all, so this must be a no-op
    seen_prompts = []

    def _fake(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        seen_prompts.append(prompt)
        return {"category": "Documents/Invoices", "confidence": 0.9, "reason": "test"}

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _fake)

    suggestion = OllamaClassifier("llama3.2", flag_handwriting=True).classify(_record("statement.pdf"), TAXONOMY)

    assert "contains_handwriting" not in seen_prompts[0]
    assert suggestion.category == "Documents/Invoices"


# --- disambiguate_filenames (only called by planner.py on a real collision) --


def _stub_classify_json_disambiguation(monkeypatch, result):
    def _fake(model, prompt, timeout_seconds=classifier_module.DEFAULT_TIMEOUT_SECONDS):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(classifier_module.ollama_client, "classify_json", _fake)


def test_disambiguate_filenames_is_a_noop_by_default():
    name_a, name_b = OllamaClassifier("llama3.2").disambiguate_filenames(
        _record("a.pdf", content_snippet="A" * 300), _record("b.pdf", content_snippet="B" * 300)
    )

    assert (name_a, name_b) == (None, None)


def test_disambiguate_filenames_returns_both_names_when_enabled(monkeypatch):
    _stub_classify_json_disambiguation(
        monkeypatch,
        {"filename_a": "Project Draft Report", "filename_b": "Project Final Report", "reason": "test"},
    )

    name_a, name_b = OllamaClassifier("llama3.2", suggest_filenames_text=True).disambiguate_filenames(
        _record("a.pdf", content_snippet="A" * 300), _record("b.pdf", content_snippet="B" * 300)
    )

    assert (name_a, name_b) == ("Project Draft Report", "Project Final Report")


def test_disambiguate_filenames_requires_suggest_filenames_text(monkeypatch):
    _stub_classify_json_disambiguation(
        monkeypatch, {"filename_a": "A", "filename_b": "B", "reason": "test"}
    )

    name_a, name_b = OllamaClassifier("llama3.2", suggest_filenames_text=False).disambiguate_filenames(
        _record("a.pdf", content_snippet="A" * 300), _record("b.pdf", content_snippet="B" * 300)
    )

    assert (name_a, name_b) == (None, None)


def test_disambiguate_filenames_never_fires_for_source_code(monkeypatch):
    _stub_classify_json_disambiguation(
        monkeypatch, {"filename_a": "A", "filename_b": "B", "reason": "test"}
    )

    name_a, name_b = OllamaClassifier("llama3.2", suggest_filenames_text=True).disambiguate_filenames(
        _record("a.py", content_snippet="A" * 300), _record("b.pdf", content_snippet="B" * 300)
    )

    assert (name_a, name_b) == (None, None)


def test_disambiguate_filenames_requires_content_on_both_sides(monkeypatch):
    _stub_classify_json_disambiguation(
        monkeypatch, {"filename_a": "A", "filename_b": "B", "reason": "test"}
    )

    name_a, name_b = OllamaClassifier("llama3.2", suggest_filenames_text=True).disambiguate_filenames(
        _record("a.pdf", content_snippet=None), _record("b.pdf", content_snippet="B" * 300)
    )

    assert (name_a, name_b) == (None, None)


def test_disambiguate_filenames_degrades_to_noop_on_ollama_error(monkeypatch):
    _stub_classify_json_disambiguation(monkeypatch, OllamaError("ollama unreachable"))

    name_a, name_b = OllamaClassifier("llama3.2", suggest_filenames_text=True).disambiguate_filenames(
        _record("a.pdf", content_snippet="A" * 300), _record("b.pdf", content_snippet="B" * 300)
    )

    assert (name_a, name_b) == (None, None)


def test_disambiguate_filenames_sanitizes_each_name_independently(monkeypatch):
    # a bad name for one side must not sink an otherwise-good name for the
    # other - same "degrade independently" philosophy as _sanitize_filename
    # elsewhere
    _stub_classify_json_disambiguation(
        monkeypatch, {"filename_a": "../../etc/passwd", "filename_b": "Project Final Report", "reason": "test"}
    )

    name_a, name_b = OllamaClassifier("llama3.2", suggest_filenames_text=True).disambiguate_filenames(
        _record("a.pdf", content_snippet="A" * 300), _record("b.pdf", content_snippet="B" * 300)
    )

    assert name_a is None
    assert name_b == "Project Final Report"


def test_hybrid_classifier_reaches_the_llm_backed_disambiguation():
    # the same class of bug fixed for vision: without a passthrough,
    # RuleBasedClassifier's inherited no-op would always win and the real
    # answer underneath would never be reached
    fast = RuleBasedClassifier()
    fallback = _FixedDisambiguator(("Draft", "Final"))

    result = HybridClassifier(fast, fallback).disambiguate_filenames(
        _record("a.pdf"), _record("b.pdf")
    )

    assert result == ("Draft", "Final")


def test_caching_classifier_passes_disambiguation_through_to_the_inner_classifier(tmp_path):
    from siftr.storage.cache import CachingClassifier, ClassificationCache

    inner = _FixedDisambiguator(("Draft", "Final"))
    cache = ClassificationCache(tmp_path / "cache.jsonl")
    caching = CachingClassifier(inner, cache, "llama3.2")

    result = caching.disambiguate_filenames(_record("a.pdf"), _record("b.pdf"))

    assert result == ("Draft", "Final")


def test_deferring_classifier_passes_disambiguation_through():
    inner = _FixedDisambiguator(("Draft", "Final"))

    result = DeferringClassifier(inner, _vision_predicate("llava:7b")).disambiguate_filenames(
        _record("a.pdf"), _record("b.pdf")
    )

    assert result == ("Draft", "Final")


class _FixedDisambiguator(RuleBasedClassifier):
    """A stand-in Classifier whose disambiguate_filenames always returns a
    fixed pair, so wrapper passthroughs can be tested without a real model."""

    def __init__(self, names: tuple[str | None, str | None]):
        self._names = names

    def disambiguate_filenames(self, record_a, record_b):
        return self._names
