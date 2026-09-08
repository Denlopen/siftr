from datetime import datetime
from pathlib import Path

import pytest

from siftr.core.classifier import Classifier, Suggestion
from siftr.core.planner import build_plan
from siftr.models import FileRecord

TAXONOMY = {"Images/Photos": "photos, camera images"}


class FakeClassifier(Classifier):
    """Returns a pre-scripted Suggestion per filename, so tests control
    exactly what the planner has to react to without a real classifier.

    disambiguate_filenames is left at the base Classifier's (None, None)
    no-op unless a test passes disambiguation_result - matches how
    RuleBasedClassifier and an opted-out OllamaClassifier actually behave.
    """

    def __init__(self, suggestions_by_filename: dict[str, Suggestion], disambiguation_result=None):
        self._suggestions = suggestions_by_filename
        self._disambiguation_result = disambiguation_result

    def classify(self, record: FileRecord, taxonomy: dict[str, str]) -> Suggestion:
        return self._suggestions[record.path.name]

    def disambiguate_filenames(self, record_a: FileRecord, record_b: FileRecord) -> tuple[str | None, str | None]:
        if self._disambiguation_result is None:
            return super().disambiguate_filenames(record_a, record_b)
        return self._disambiguation_result


def _record(watch_dir: Path, name: str, **overrides) -> FileRecord:
    defaults = dict(
        path=watch_dir / name,
        size_bytes=1,
        modified_at=datetime.now(),
        extension=Path(name).suffix.lower(),
    )
    return FileRecord(**{**defaults, **overrides})


def test_builds_a_proposal_matching_the_suggestion(tmp_path: Path):
    record = _record(tmp_path, "vacation.jpg")
    suggestion = Suggestion(
        category="Images/Photos",
        destination_subpath="Images/Photos/vacation.jpg",
        confidence=1.0,
        reason="extension always maps here",
    )
    classifier = FakeClassifier({"vacation.jpg": suggestion})

    plan = build_plan([record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert len(plan.proposals) == 1
    proposal = plan.proposals[0]
    assert proposal.source == record.path
    assert proposal.destination == tmp_path / "Images/Photos/vacation.jpg"
    assert proposal.category == "Images/Photos"
    assert proposal.confidence == 1.0
    assert proposal.approved is None


def test_plan_carries_a_batch_id_and_timestamp(tmp_path: Path):
    plan = build_plan([], tmp_path, FakeClassifier({}), TAXONOMY, confidence_threshold=0.6)

    assert plan.batch_id
    assert isinstance(plan.created_at, datetime)


def test_suggestion_below_confidence_threshold_is_dropped(tmp_path: Path):
    record = _record(tmp_path, "maybe.jpg")
    suggestion = Suggestion(
        category="Images/Photos",
        destination_subpath="Images/Photos/maybe.jpg",
        confidence=0.4,
        reason="unsure",
    )
    classifier = FakeClassifier({"maybe.jpg": suggestion})

    plan = build_plan([record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert plan.proposals == []


def test_a_failed_classification_is_reported_separately_from_no_match(tmp_path: Path):
    record = _record(tmp_path, "broken.jpg")
    suggestion = Suggestion(
        category="Unsorted", destination_subpath="", confidence=0.0,
        reason="ollama classification failed: connection refused", failed=True,
    )
    classifier = FakeClassifier({"broken.jpg": suggestion})

    plan = build_plan([record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.0)

    assert plan.proposals == []  # a failure is never a proposal, same as an honest "nothing fit"
    assert plan.failures == [("broken.jpg", "ollama classification failed: connection refused")]


def test_no_destination_suggestion_is_dropped_even_at_zero_threshold(tmp_path: Path):
    record = _record(tmp_path, "notes.xyz")
    suggestion = Suggestion(category="Unsorted", destination_subpath="", confidence=0.0, reason="no rule")
    classifier = FakeClassifier({"notes.xyz": suggestion})

    plan = build_plan([record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.0)

    assert plan.proposals == []


def test_two_files_proposed_to_the_same_destination_get_disambiguated(tmp_path: Path):
    records = [_record(tmp_path, "a.jpg"), _record(tmp_path, "b.jpg")]
    same_suggestion = Suggestion(
        category="Images/Photos",
        destination_subpath="Images/Photos/vacation.jpg",
        confidence=1.0,
        reason="both look the same to a dumb rule",
    )
    classifier = FakeClassifier({"a.jpg": same_suggestion, "b.jpg": same_suggestion})

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    destinations = {p.destination for p in plan.proposals}
    assert destinations == {
        tmp_path / "Images/Photos/vacation.jpg",
        tmp_path / "Images/Photos/vacation (1).jpg",
    }


def test_existing_file_on_disk_counts_as_taken(tmp_path: Path):
    existing = tmp_path / "Images/Photos/vacation.jpg"
    existing.parent.mkdir(parents=True)
    existing.write_text("already here")

    record = _record(tmp_path, "new.jpg")
    suggestion = Suggestion(
        category="Images/Photos",
        destination_subpath="Images/Photos/vacation.jpg",
        confidence=1.0,
        reason="rule match",
    )
    classifier = FakeClassifier({"new.jpg": suggestion})

    plan = build_plan([record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert plan.proposals[0].destination == tmp_path / "Images/Photos/vacation (1).jpg"


def test_file_already_at_its_suggested_destination_is_not_reproposed(tmp_path: Path):
    # e.g. a rerun scanning a folder it already organized on a previous run -
    # the file's current path IS the suggested destination, so there's
    # nothing to do. Without this check, planner's own dedup logic would see
    # the file "occupying" its own destination and rename it to "(1)".
    already_filed = tmp_path / "Images" / "Photos" / "vacation.jpg"
    already_filed.parent.mkdir(parents=True)
    already_filed.write_text("already here")
    record = FileRecord(
        path=already_filed,
        size_bytes=1,
        modified_at=datetime.now(),
        extension=".jpg",
    )
    suggestion = Suggestion(
        category="Images/Photos",
        destination_subpath="Images/Photos/vacation.jpg",
        confidence=1.0,
        reason="extension always maps here",
    )
    classifier = FakeClassifier({"vacation.jpg": suggestion})

    plan = build_plan([record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert plan.proposals == []


def test_destination_escaping_watch_dir_is_refused(tmp_path: Path):
    record = _record(tmp_path, "evil.jpg")
    suggestion = Suggestion(
        category="Images/Photos",
        destination_subpath="../../etc/passwd",
        confidence=1.0,
        reason="a hallucinating LLM classifier",
    )
    classifier = FakeClassifier({"evil.jpg": suggestion})

    plan = build_plan([record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    # never proposed...
    assert plan.proposals == []
    # ...and reported, rather than vanishing silently
    [(name, reason)] = plan.failures
    assert name == "evil.jpg"
    assert "resolves outside" in reason


def test_one_escaping_destination_does_not_cost_the_rest_of_the_plan(tmp_path: Path):
    # Refusing the escaping file is the whole point of this module; refusing
    # every other file in the same batch alongside it was collateral damage.
    evil = _record(tmp_path, "evil.jpg")
    fine = _record(tmp_path, "holiday.jpg")
    classifier = FakeClassifier(
        {
            "evil.jpg": Suggestion(
                category="Images/Photos",
                destination_subpath="../../etc/passwd",
                confidence=1.0,
                reason="a hallucinating LLM classifier",
            ),
            "holiday.jpg": Suggestion(
                category="Images/Photos",
                destination_subpath="Images/Photos/holiday.jpg",
                confidence=1.0,
                reason="an ordinary photo",
            ),
        }
    )

    plan = build_plan([evil, fine], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert [p.source.name for p in plan.proposals] == ["holiday.jpg"]
    assert [name for name, _ in plan.failures] == ["evil.jpg"]


def test_a_classifier_that_raises_costs_only_that_file(tmp_path: Path):
    # classify() is documented never to raise, but a cache write hitting a
    # full disk (or a bug in any of the wrapper classifiers) lands here.
    # It used to escape as_completed() and destroy the entire batch.
    class _Exploding(FakeClassifier):
        def classify(self, record, taxonomy):
            if record.path.name == "bad.jpg":
                raise OSError("no space left on device")
            return super().classify(record, taxonomy)

    good = Suggestion(
        category="Images/Photos",
        destination_subpath="Images/Photos/good.jpg",
        confidence=1.0,
        reason="fine",
    )
    classifier = _Exploding({"good.jpg": good})

    plan = build_plan(
        [_record(tmp_path, "bad.jpg"), _record(tmp_path, "good.jpg")],
        tmp_path,
        classifier,
        TAXONOMY,
        confidence_threshold=0.6,
    )

    assert [p.source.name for p in plan.proposals] == ["good.jpg"]
    [(name, reason)] = plan.failures
    assert name == "bad.jpg"
    assert "no space left on device" in reason


@pytest.mark.parametrize("max_workers", [1, 4])
def test_a_raising_classifier_is_isolated_on_both_the_serial_and_threaded_paths(tmp_path, max_workers):
    class _Exploding(FakeClassifier):
        def classify(self, record, taxonomy):
            raise RuntimeError("boom")

    plan = build_plan(
        [_record(tmp_path, "a.jpg"), _record(tmp_path, "b.jpg")],
        tmp_path,
        _Exploding({}),
        TAXONOMY,
        confidence_threshold=0.6,
        max_workers=max_workers,
    )

    assert plan.proposals == []
    assert sorted(name for name, _ in plan.failures) == ["a.jpg", "b.jpg"]


# --- duplicate detection (best-effort, informational only) -----------------

_REPORT_SNIPPET = (
    "Faculty of Information Science And Technology, Universiti Kebangsaan Malaysia. "
    "Project Title: Knowledge Acquisition and Representation - Multi-Hop Question "
    "Answering using LLM RAG. Instructor: Dr Wandeep Kaur. Group members: Ahmad, "
    "Sadiq, Ammar, Sharique, Ainesh. Introduction: this project explores retrieval "
    "augmented generation for complex multi-hop questions across documents."
)
_UNRELATED_SNIPPET = (
    "Invoice from Acme Hardware Supplies. Bill to: John Doe, 42 Example Street. "
    "Items: 3x hex bolts, 2x wood screws, 1x hinge set. Subtotal 45.20, tax 2.71, "
    "total due 47.91. Payment terms: net 30 days from date of this statement."
)

def test_near_duplicate_files_in_the_same_category_get_flagged():
    from datetime import timedelta

    older = datetime(2026, 1, 1)
    newer = older + timedelta(days=3)

    def _suggestion(name):
        return Suggestion(
            category="University/Coursework",
            destination_subpath=f"University/Coursework/{name}",
            confidence=0.9,
            reason="test",
        )

    watch_dir = Path("/watched")

    r1 = FileRecord(
        path=watch_dir / "draft.pdf", size_bytes=1, modified_at=older,
        extension=".pdf", content_snippet=_REPORT_SNIPPET,
    )
    r2 = FileRecord(
        path=watch_dir / "final.pdf", size_bytes=1, modified_at=newer,
        extension=".pdf", content_snippet=_REPORT_SNIPPET,
    )
    classifier = FakeClassifier({"draft.pdf": _suggestion("draft.pdf"), "final.pdf": _suggestion("final.pdf")})

    plan = build_plan([r1, r2], watch_dir, classifier, TAXONOMY, confidence_threshold=0.6)

    by_name = {p.source.name: p for p in plan.proposals}
    assert "final.pdf" in by_name["draft.pdf"].duplicate_note
    assert "this one is older" in by_name["draft.pdf"].duplicate_note
    assert "draft.pdf" in by_name["final.pdf"].duplicate_note
    assert "this one is newer" in by_name["final.pdf"].duplicate_note


def test_a_new_file_duplicating_an_already_organized_one_is_still_flagged(tmp_path: Path):
    # the "skip old-vs-old comparisons" optimization must never blind
    # duplicate detection to a genuinely new file duplicating something
    # already filed away - only stale-vs-stale pairs are skipped
    already_filed = tmp_path / "University" / "Coursework" / "old_report.pdf"
    already_filed.parent.mkdir(parents=True)
    already_filed.write_text("already here")
    new_file = tmp_path / "new_report.pdf"
    new_file.write_text("brand new")

    old_record = FileRecord(
        path=already_filed, size_bytes=1, modified_at=datetime.now(),
        extension=".pdf", content_snippet=_REPORT_SNIPPET,
    )
    new_record = FileRecord(
        path=new_file, size_bytes=1, modified_at=datetime.now(),
        extension=".pdf", content_snippet=_REPORT_SNIPPET,
    )

    def _suggestion(name):
        return Suggestion(
            category="University/Coursework", destination_subpath=f"University/Coursework/{name}",
            confidence=0.9, reason="test",
        )
    classifier = FakeClassifier({"old_report.pdf": _suggestion("old_report.pdf"), "new_report.pdf": _suggestion("new_report.pdf")})

    plan = build_plan([old_record, new_record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert len(plan.proposals) == 1  # the already-organized file is never proposed either way
    assert "old_report.pdf" in plan.proposals[0].duplicate_note


def test_unrelated_files_in_the_same_category_are_not_flagged(tmp_path: Path):
    r1 = FileRecord(
        path=tmp_path / "report.pdf", size_bytes=1, modified_at=datetime.now(),
        extension=".pdf", content_snippet=_REPORT_SNIPPET,
    )
    r2 = FileRecord(
        path=tmp_path / "invoice.pdf", size_bytes=1, modified_at=datetime.now(),
        extension=".pdf", content_snippet=_UNRELATED_SNIPPET,
    )
    suggestion_a = Suggestion(category="University/Coursework", destination_subpath="University/Coursework/report.pdf", confidence=0.9, reason="test")
    suggestion_b = Suggestion(category="University/Coursework", destination_subpath="University/Coursework/invoice.pdf", confidence=0.9, reason="test")
    classifier = FakeClassifier({"report.pdf": suggestion_a, "invoice.pdf": suggestion_b})

    plan = build_plan([r1, r2], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert all(p.duplicate_note is None for p in plan.proposals)


def test_similar_files_in_different_categories_are_not_flagged(tmp_path: Path):
    # same content, but proposed for different folders - comparison is
    # scoped to same-category pairs, both for cost and because two files
    # headed to different destinations are rarely "the same document" in
    # any sense that matters for a duplicate warning
    r1 = FileRecord(
        path=tmp_path / "a.pdf", size_bytes=1, modified_at=datetime.now(),
        extension=".pdf", content_snippet=_REPORT_SNIPPET,
    )
    r2 = FileRecord(
        path=tmp_path / "b.pdf", size_bytes=1, modified_at=datetime.now(),
        extension=".pdf", content_snippet=_REPORT_SNIPPET,
    )
    suggestion_a = Suggestion(category="University/Coursework", destination_subpath="University/Coursework/a.pdf", confidence=0.9, reason="test")
    suggestion_b = Suggestion(category="Documents/Invoices", destination_subpath="Documents/Invoices/b.pdf", confidence=0.9, reason="test")
    classifier = FakeClassifier({"a.pdf": suggestion_a, "b.pdf": suggestion_b})

    plan = build_plan([r1, r2], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert all(p.duplicate_note is None for p in plan.proposals)


def test_short_snippets_are_never_compared_even_if_identical(tmp_path: Path):
    # a short, generic match ("Invoice") is not meaningful evidence of
    # actual duplication - the length floor exists specifically to avoid
    # flagging coincidental short matches
    short_text = "Invoice total due"
    r1 = FileRecord(path=tmp_path / "a.pdf", size_bytes=1, modified_at=datetime.now(), extension=".pdf", content_snippet=short_text)
    r2 = FileRecord(path=tmp_path / "b.pdf", size_bytes=1, modified_at=datetime.now(), extension=".pdf", content_snippet=short_text)
    suggestion_a = Suggestion(category="University/Coursework", destination_subpath="University/Coursework/a.pdf", confidence=0.9, reason="test")
    suggestion_b = Suggestion(category="University/Coursework", destination_subpath="University/Coursework/b.pdf", confidence=0.9, reason="test")
    classifier = FakeClassifier({"a.pdf": suggestion_a, "b.pdf": suggestion_b})

    plan = build_plan([r1, r2], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert all(p.duplicate_note is None for p in plan.proposals)


def test_files_with_no_content_snippet_are_never_flagged(tmp_path: Path):
    r1 = FileRecord(path=tmp_path / "a.jpg", size_bytes=1, modified_at=datetime.now(), extension=".jpg")
    r2 = FileRecord(path=tmp_path / "b.jpg", size_bytes=1, modified_at=datetime.now(), extension=".jpg")
    suggestion_a = Suggestion(category="Images/Photos", destination_subpath="Images/Photos/a.jpg", confidence=0.9, reason="test")
    suggestion_b = Suggestion(category="Images/Photos", destination_subpath="Images/Photos/b.jpg", confidence=0.9, reason="test")
    classifier = FakeClassifier({"a.jpg": suggestion_a, "b.jpg": suggestion_b})

    plan = build_plan([r1, r2], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert all(p.duplicate_note is None for p in plan.proposals)


def test_duplicate_note_never_blocks_the_move_itself(tmp_path: Path):
    # this is purely informational - both files still get proposed to move
    r1 = FileRecord(path=tmp_path / "a.pdf", size_bytes=1, modified_at=datetime.now(), extension=".pdf", content_snippet=_REPORT_SNIPPET)
    r2 = FileRecord(path=tmp_path / "b.pdf", size_bytes=1, modified_at=datetime.now(), extension=".pdf", content_snippet=_REPORT_SNIPPET)
    suggestion_a = Suggestion(category="University/Coursework", destination_subpath="University/Coursework/a.pdf", confidence=0.9, reason="test")
    suggestion_b = Suggestion(category="University/Coursework", destination_subpath="University/Coursework/b.pdf", confidence=0.9, reason="test")
    classifier = FakeClassifier({"a.pdf": suggestion_a, "b.pdf": suggestion_b})

    plan = build_plan([r1, r2], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert len(plan.proposals) == 2
    assert all(p.duplicate_note is not None for p in plan.proposals)


# --- collision disambiguation (classifier gets one chance before "(1)") ---


def test_classifier_disambiguation_is_used_instead_of_a_numeric_suffix(tmp_path: Path):
    same_suggestion_a = Suggestion(
        category="Images/Photos", destination_subpath="Images/Photos/vacation.jpg", confidence=1.0, reason="test"
    )
    same_suggestion_b = Suggestion(
        category="Images/Photos", destination_subpath="Images/Photos/vacation.jpg", confidence=1.0, reason="test"
    )
    classifier = FakeClassifier(
        {"a.jpg": same_suggestion_a, "b.jpg": same_suggestion_b},
        disambiguation_result=("Beach Trip", "City Trip"),
    )
    # similar-enough content is required for disambiguation to even be
    # attempted (see "unrelated files aren't disambiguated" below) - these
    # two are meant to look like plausible near-duplicates of each other
    records = [
        _record(tmp_path, "a.jpg", content_snippet=_REPORT_SNIPPET),
        _record(tmp_path, "b.jpg", content_snippet=_REPORT_SNIPPET),
    ]

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    destinations = {p.destination for p in plan.proposals}
    assert destinations == {
        tmp_path / "Images/Photos/Beach Trip.jpg",
        tmp_path / "Images/Photos/City Trip.jpg",
    }


def test_no_disambiguation_opinion_falls_back_to_the_numeric_suffix(tmp_path: Path):
    # this is the existing, unchanged behavior - RuleBasedClassifier (and
    # FakeClassifier by default) never has an opinion here
    same_suggestion = Suggestion(
        category="Images/Photos", destination_subpath="Images/Photos/vacation.jpg", confidence=1.0, reason="test"
    )
    classifier = FakeClassifier({"a.jpg": same_suggestion, "b.jpg": same_suggestion})
    records = [_record(tmp_path, "a.jpg"), _record(tmp_path, "b.jpg")]

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    destinations = {p.destination for p in plan.proposals}
    assert destinations == {
        tmp_path / "Images/Photos/vacation.jpg",
        tmp_path / "Images/Photos/vacation (1).jpg",
    }


def test_a_partial_disambiguation_answer_falls_back_to_the_numeric_suffix(tmp_path: Path):
    # only one side named - not enough to tell the two apart, so this must
    # not half-apply a rename to just one of them
    same_suggestion = Suggestion(
        category="Images/Photos", destination_subpath="Images/Photos/vacation.jpg", confidence=1.0, reason="test"
    )
    classifier = FakeClassifier(
        {"a.jpg": same_suggestion, "b.jpg": same_suggestion},
        disambiguation_result=("Beach Trip", None),
    )
    records = [_record(tmp_path, "a.jpg"), _record(tmp_path, "b.jpg")]

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    destinations = {p.destination for p in plan.proposals}
    assert destinations == {
        tmp_path / "Images/Photos/vacation.jpg",
        tmp_path / "Images/Photos/vacation (1).jpg",
    }


def test_identical_disambiguation_names_fall_back_to_the_numeric_suffix(tmp_path: Path):
    # a classifier that "disambiguates" both files to the same name hasn't
    # actually told them apart - treat it the same as no opinion at all
    same_suggestion = Suggestion(
        category="Images/Photos", destination_subpath="Images/Photos/vacation.jpg", confidence=1.0, reason="test"
    )
    classifier = FakeClassifier(
        {"a.jpg": same_suggestion, "b.jpg": same_suggestion},
        disambiguation_result=("Same Name", "Same Name"),
    )
    records = [_record(tmp_path, "a.jpg"), _record(tmp_path, "b.jpg")]

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    destinations = {p.destination for p in plan.proposals}
    assert destinations == {
        tmp_path / "Images/Photos/vacation.jpg",
        tmp_path / "Images/Photos/vacation (1).jpg",
    }


def test_three_way_collision_is_left_to_the_numeric_suffix(tmp_path: Path):
    # scoped to exact two-way collisions - a third file colliding too is
    # left entirely to the ordinary fallback, disambiguation is never called
    same_suggestion = Suggestion(
        category="Images/Photos", destination_subpath="Images/Photos/vacation.jpg", confidence=1.0, reason="test"
    )
    classifier = FakeClassifier(
        {"a.jpg": same_suggestion, "b.jpg": same_suggestion, "c.jpg": same_suggestion},
        disambiguation_result=("Beach Trip", "City Trip"),
    )
    records = [_record(tmp_path, "a.jpg"), _record(tmp_path, "b.jpg"), _record(tmp_path, "c.jpg")]

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    destinations = {p.destination for p in plan.proposals}
    assert destinations == {
        tmp_path / "Images/Photos/vacation.jpg",
        tmp_path / "Images/Photos/vacation (1).jpg",
        tmp_path / "Images/Photos/vacation (2).jpg",
    }


def test_disambiguated_names_do_not_collide_with_an_unrelated_proposal(tmp_path: Path):
    # a disambiguated name that happens to collide with a third, unrelated
    # proposal still goes through the ordinary suffix fallback afterward
    colliding_suggestion = Suggestion(
        category="Images/Photos", destination_subpath="Images/Photos/vacation.jpg", confidence=1.0, reason="test"
    )
    other_suggestion = Suggestion(
        category="Images/Photos", destination_subpath="Images/Photos/Beach Trip.jpg", confidence=1.0, reason="test"
    )
    classifier = FakeClassifier(
        {"a.jpg": colliding_suggestion, "b.jpg": colliding_suggestion, "c.jpg": other_suggestion},
        disambiguation_result=("Beach Trip", "City Trip"),
    )
    records = [
        _record(tmp_path, "a.jpg", content_snippet=_REPORT_SNIPPET),
        _record(tmp_path, "b.jpg", content_snippet=_REPORT_SNIPPET),
        _record(tmp_path, "c.jpg"),
    ]

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    destinations = {p.destination for p in plan.proposals}
    assert tmp_path / "Images/Photos/City Trip.jpg" in destinations
    assert tmp_path / "Images/Photos/Beach Trip.jpg" in destinations
    assert tmp_path / "Images/Photos/Beach Trip (1).jpg" in destinations


def test_unrelated_files_that_share_a_destination_are_not_disambiguated(tmp_path: Path):
    # two files with genuinely different content that just happen to land on
    # the same category+filename aren't "two versions of the same document" -
    # even a classifier willing to offer an opinion must not be asked, and
    # the plain "(1)" suffix fallback should win instead
    same_suggestion = Suggestion(
        category="University/Coursework", destination_subpath="University/Coursework/report.pdf",
        confidence=1.0, reason="test",
    )
    classifier = FakeClassifier(
        {"a.pdf": same_suggestion, "b.pdf": same_suggestion},
        disambiguation_result=("Beach Trip", "City Trip"),  # would be used if asked - it must not be asked
    )
    records = [
        _record(tmp_path, "a.pdf", content_snippet=_REPORT_SNIPPET),
        _record(tmp_path, "b.pdf", content_snippet=_UNRELATED_SNIPPET),
    ]

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    destinations = {p.destination for p in plan.proposals}
    assert destinations == {
        tmp_path / "University/Coursework/report.pdf",
        tmp_path / "University/Coursework/report (1).pdf",
    }


def test_an_already_organized_file_is_never_swept_into_a_disambiguation_rename(tmp_path: Path):
    # regression test: a brand-new, unrelated file that happens to classify
    # to the exact same destination as a file that's already sitting there
    # correctly must never cause that already-correct file to be renamed -
    # only the new arrival should ever become a proposal
    already_filed = tmp_path / "University" / "Coursework" / "report.pdf"
    already_filed.parent.mkdir(parents=True)
    already_filed.write_text("old stable content, already correctly organized")
    incoming = tmp_path / "incoming.pdf"
    incoming.write_text("brand new, unrelated content")

    already_organized_record = FileRecord(
        path=already_filed, size_bytes=1, modified_at=datetime.now(),
        extension=".pdf", content_snippet=_REPORT_SNIPPET,
    )
    incoming_record = FileRecord(
        path=incoming, size_bytes=1, modified_at=datetime.now(),
        extension=".pdf", content_snippet=_REPORT_SNIPPET,  # similar enough that disambiguation *would* fire if allowed to
    )
    same_suggestion = Suggestion(
        category="University/Coursework", destination_subpath="University/Coursework/report.pdf",
        confidence=1.0, reason="test",
    )
    classifier = FakeClassifier(
        {"report.pdf": same_suggestion, "incoming.pdf": same_suggestion},
        disambiguation_result=("report - old", "report - new"),
    )

    plan = build_plan(
        [already_organized_record, incoming_record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6
    )

    assert len(plan.proposals) == 1
    assert plan.proposals[0].source == incoming
    assert plan.proposals[0].destination == tmp_path / "University/Coursework/report (1).pdf"


# --- concurrent classification (max_workers) -------------------------------


def test_results_stay_correctly_paired_with_their_records_under_concurrency(tmp_path: Path):
    names = [f"file{i}.jpg" for i in range(20)]
    records = [_record(tmp_path, name) for name in names]
    suggestions = {
        name: Suggestion(
            category="Images/Photos",
            destination_subpath=f"Images/Photos/{name}",
            confidence=0.9,
            reason=f"reason for {name}",
        )
        for name in names
    }
    classifier = FakeClassifier(suggestions)

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6, max_workers=4)

    by_name = {p.source.name: p for p in plan.proposals}
    assert set(by_name) == set(names)
    for name, proposal in by_name.items():
        assert proposal.reason == f"reason for {name}"


def test_max_workers_1_runs_sequentially_and_gives_the_same_result(tmp_path: Path):
    record = _record(tmp_path, "vacation.jpg")
    suggestion = Suggestion(
        category="Images/Photos",
        destination_subpath="Images/Photos/vacation.jpg",
        confidence=0.9,
        reason="test",
    )
    classifier = FakeClassifier({"vacation.jpg": suggestion})

    plan = build_plan([record], tmp_path, classifier, TAXONOMY, confidence_threshold=0.6, max_workers=1)

    assert len(plan.proposals) == 1
    assert plan.proposals[0].reason == "test"


# --- on_progress (siftr run's "classifying... N/M" indicator) --------------


def test_on_progress_reports_each_file_in_order_when_sequential(tmp_path: Path):
    names = [f"file{i}.jpg" for i in range(3)]
    records = [_record(tmp_path, name) for name in names]
    suggestion = Suggestion(category="Images/Photos", destination_subpath="Images/Photos/x.jpg", confidence=0.9, reason="test")
    classifier = FakeClassifier({name: suggestion for name in names})
    calls = []

    build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6, max_workers=1, on_progress=lambda done, total: calls.append((done, total)))

    assert calls == [(1, 3), (2, 3), (3, 3)]


def test_on_progress_reports_every_file_exactly_once_when_concurrent(tmp_path: Path):
    names = [f"file{i}.jpg" for i in range(10)]
    records = [_record(tmp_path, name) for name in names]
    suggestion = Suggestion(category="Images/Photos", destination_subpath="Images/Photos/x.jpg", confidence=0.9, reason="test")
    classifier = FakeClassifier({name: suggestion for name in names})
    calls = []

    build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6, max_workers=4, on_progress=lambda done, total: calls.append((done, total)))

    # completion order under concurrency isn't guaranteed, but every file
    # must be counted exactly once and the run must finish at N/N
    assert [done for done, _ in calls] == list(range(1, 11))
    assert calls[-1] == (10, 10)


def test_on_progress_is_never_called_for_an_empty_batch(tmp_path: Path):
    calls = []

    build_plan([], tmp_path, FakeClassifier({}), TAXONOMY, confidence_threshold=0.6, on_progress=lambda done, total: calls.append((done, total)))

    assert calls == []


def test_a_slot_being_vacated_this_batch_is_offered_to_the_incoming_file(tmp_path: Path):
    # a.jpg is moving out of Images/, and b.jpg is proposed to land exactly
    # where it currently sits. The slot is about to be free, so pushing the
    # arrival to "vacation (1).jpg" over it is a worse name for no reason.
    leaving = tmp_path / "Images" / "vacation.jpg"
    leaving.parent.mkdir(parents=True)
    leaving.write_text("moving out")
    arriving = tmp_path / "vacation.jpg"
    arriving.write_text("moving in")

    classifier = FakeClassifier(
        {
            "vacation.jpg": Suggestion(
                category="Images/Photos",
                destination_subpath="Images/Photos/vacation.jpg",
                confidence=1.0,
                reason="both classify the same way",
            ),
        }
    )
    records = [
        FileRecord(path=leaving, size_bytes=1, modified_at=datetime.now(), extension=".jpg"),
        FileRecord(path=arriving, size_bytes=1, modified_at=datetime.now(), extension=".jpg"),
    ]

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    by_source = {p.source: p.destination for p in plan.proposals}
    assert by_source[leaving] == tmp_path / "Images/Photos/vacation.jpg"
    # the arrival still gets suffixed - the slot is taken by the mover above,
    # which is what taken_destinations is for
    assert by_source[arriving] == tmp_path / "Images/Photos/vacation (1).jpg"


def test_a_file_that_is_staying_put_never_has_its_slot_offered_away(tmp_path: Path):
    # The dangerous direction of the same change. The occupant classifies
    # below the threshold, so it isn't proposed and isn't going anywhere -
    # treating its location as about-to-be-free would propose moving the
    # arrival on top of a file nobody agreed to move.
    staying = tmp_path / "Images" / "Photos" / "keeper.jpg"
    staying.parent.mkdir(parents=True)
    staying.write_text("not going anywhere")
    arriving = tmp_path / "new.jpg"
    arriving.write_text("moving in")

    classifier = FakeClassifier(
        {
            # somewhere else (so it isn't "already organized"), but too
            # unsure to actually be proposed
            "keeper.jpg": Suggestion(
                category="Images/Photos",
                destination_subpath="Images/Screenshots/keeper.jpg",
                confidence=0.3,
                reason="unsure, stays put",
            ),
            "new.jpg": Suggestion(
                category="Images/Photos",
                destination_subpath="Images/Photos/keeper.jpg",
                confidence=1.0,
                reason="confident about the new arrival",
            ),
        }
    )
    records = [
        FileRecord(path=staying, size_bytes=1, modified_at=datetime.now(), extension=".jpg"),
        FileRecord(path=arriving, size_bytes=1, modified_at=datetime.now(), extension=".jpg"),
    ]

    plan = build_plan(records, tmp_path, classifier, TAXONOMY, confidence_threshold=0.6)

    assert [p.source for p in plan.proposals] == [arriving]  # the occupant stays
    assert plan.proposals[0].destination == tmp_path / "Images/Photos/keeper (1).jpg"
