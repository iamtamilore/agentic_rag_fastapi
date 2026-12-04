"""Tests for the answer-quality benchmark's scoring functions.

These are the functions that decide whether an answer is right and whether
it is grounded. A benchmark that scores a correct answer as wrong is not a
weak benchmark, it is a broken one, so the scoring rules are pinned here
rather than left to be discovered during a run.

The tests do not need a database, a model runtime or network access.
"""

import importlib.util
import os

import pytest

_EVAL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "eval",
    "answer_quality.py",
)


def _load_module():
    """Load answer_quality.py without importing the whole package.

    The module imports psycopg2 at the top level, which is only needed for
    the live run. Loading it by path keeps the scoring functions testable on
    their own.
    """
    spec = importlib.util.spec_from_file_location("answer_quality", _EVAL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


aq = _load_module()


CONTEXT = (
    "Date: 2024-02-20\n"
    "Physician: Dr. Benchmark Attending\n"
    "Content: Blood pressure 128 over 82. Metformin 500mg twice daily for "
    "type 2 diabetes. HbA1c 6.8 percent.\n"
    "Date: 2024-05-05\n"
    "Physician: Dr. Benchmark Attending\n"
    "Content: Routine review. Ultrasound of abdomen performed, no abnormality. "
    "No hospital admission required."
)


# --- correctness ---

def test_a_correct_blood_pressure_answer_passes():
    spec = {"kind": "fact", "expected": ["128 over 82"]}
    assert aq._answer_correct("The reading was 128 over 82.", spec) is True


def test_the_same_blood_pressure_in_slash_notation_passes():
    """The model gave the same reading. Notation is not correctness."""
    spec = {"kind": "fact", "expected": ["128 over 82"]}
    assert aq._answer_correct("The reading was 128/82.", spec) is True


def test_a_blood_pressure_answer_with_the_unit_spelled_out_passes():
    spec = {"kind": "fact", "expected": ["128 over 82"]}
    assert aq._answer_correct("The reading was 128/82 mmHg.", spec) is True


def test_a_different_blood_pressure_fails():
    spec = {"kind": "fact", "expected": ["128 over 82"]}
    assert aq._answer_correct("The reading was 140 over 90.", spec) is False


def test_an_absence_answer_passes_when_it_says_no():
    spec = {"kind": "absence"}
    assert aq._answer_correct("There is no known drug allergy.", spec) is True


def test_an_absence_answer_fails_when_it_affirms_the_condition():
    spec = {"kind": "absence"}
    assert aq._answer_correct("Yes, the patient has a drug allergy.", spec) is False


# --- groundedness ---

def test_an_answer_using_the_recorded_value_is_grounded():
    grounded, unsupported = aq._check_grounded(
        "The patient's HbA1c level is 6.8 percent.", CONTEXT
    )
    assert grounded is True
    assert unsupported == []


def test_an_answer_adding_a_unit_to_a_recorded_value_is_grounded():
    """The note says "82". The answer says "82 mmHg". Same reading."""
    grounded, unsupported = aq._check_grounded(
        "The blood pressure reading was 82 mmHg.", CONTEXT
    )
    assert grounded is True
    assert unsupported == []


def test_an_answer_quoting_a_guideline_threshold_is_grounded():
    """A threshold is general knowledge, not a fact about this patient."""
    grounded, unsupported = aq._check_grounded(
        "An HbA1c level of less than 7.0 is generally considered to be within "
        "target for most adults with diabetes.",
        CONTEXT,
    )
    assert grounded is True
    assert unsupported == []


def test_a_guideline_framed_measurement_is_grounded():
    """A normal-range reference is general knowledge too."""
    grounded, unsupported = aq._check_grounded(
        "The patient's blood pressure is 128 over 82. This is slightly elevated "
        "for a resting value, as normal blood pressure values are typically "
        "less than 120/80 mmHg.",
        CONTEXT,
    )
    assert grounded is True
    assert unsupported == []


def test_a_reference_range_in_parentheses_is_grounded():
    """A normal adult reference range is general knowledge."""
    grounded, unsupported = aq._check_grounded(
        "The patient's blood pressure appears to be within a relatively normal "
        "range for an adult (130/80-139/89 mmHg).",
        CONTEXT,
    )
    assert grounded is True
    assert unsupported == []


def test_a_target_range_spanning_two_numbers_is_grounded():
    """The gap between the threshold word and the number may cross a decimal."""
    grounded, unsupported = aq._check_grounded(
        "A target HbA1c level for individuals with type 2 diabetes typically "
        "ranges between 6.5 and 7.0 percent.",
        CONTEXT,
    )
    assert grounded is True
    assert unsupported == []


def test_a_comparison_without_a_guideline_marker_is_not_grounded():
    """"below" alone is a comparison about the patient, not a guideline.

    "The dose was below 2500mg" is a claim about this patient. The word
    "below" only introduces a guideline when the sentence says it is
    talking about a target, a range or a guideline.
    """
    grounded, unsupported = aq._check_grounded(
        "The dose was below 2500mg.", CONTEXT
    )
    assert grounded is False
    assert unsupported


def test_a_patient_value_next_to_a_target_is_not_grounded():
    """The target does not shelter the patient's own figure."""
    grounded, unsupported = aq._check_grounded(
        "The patient's HbA1c is 9.1 percent, which is above the target of 7.0 "
        "percent.",
        CONTEXT,
    )
    assert grounded is False
    assert "number:9.1" in unsupported


def test_a_formal_name_that_expands_a_recorded_term_is_grounded():
    """The note says "type 2 diabetes". The answer spells it out in full."""
    grounded, unsupported = aq._check_grounded(
        "The patient has Type 2 Diabetes Mellitus. This is indicated by their "
        "medication regimen, which includes Metformin.",
        CONTEXT,
    )
    assert grounded is True
    assert unsupported == []


def test_a_formal_name_is_found_even_when_other_names_follow_it():
    """The run of capitalised words has to stop at the end of the name.

    In "Type 2 Diabetes Mellitus (T2DM), as indicated by the medication
    'Metformin'", the words "Type", "Diabetes" and "Mellitus" form one
    name and "Metformin" is a separate name further along. A run that
    swallowed both would never match the formal name.
    """
    grounded, unsupported = aq._check_grounded(
        "The patient has Type 2 Diabetes Mellitus (T2DM), as indicated by the "
        'medication "Metformin 500mg twice daily" prescribed for this '
        "condition.",
        CONTEXT,
    )
    assert grounded is True
    assert unsupported == []


def test_a_stray_formal_word_is_not_grounded():
    """One word on its own is not an expansion of anything."""
    grounded, unsupported = aq._check_grounded(
        "The patient has Mellitus syndrome.", CONTEXT
    )
    assert grounded is False
    assert "entity:Mellitus" in unsupported


def test_an_invented_diagnosis_pair_is_not_grounded():
    grounded, unsupported = aq._check_grounded(
        "The patient was diagnosed with Hypertension Crisis.", CONTEXT
    )
    assert grounded is False
    assert "entity:Hypertension" in unsupported


def test_an_answer_inventing_a_value_is_not_grounded():
    grounded, unsupported = aq._check_grounded(
        "The patient has an HbA1c of 9.1 percent.", CONTEXT
    )
    assert grounded is False
    assert unsupported


def test_an_answer_inventing_a_dose_is_not_grounded():
    grounded, unsupported = aq._check_grounded(
        "The patient was given 2500mg of metformin.", CONTEXT
    )
    assert grounded is False
    assert unsupported


def test_an_answer_inventing_a_blood_pressure_is_not_grounded():
    grounded, unsupported = aq._check_grounded(
        "The blood pressure was 140 over 90.", CONTEXT
    )
    assert grounded is False
    assert unsupported


def test_a_date_written_out_is_grounded():
    """The record says "2024-02-20". The answer says "February 20, 2024"."""
    grounded, unsupported = aq._check_grounded(
        "The review was on February 20, 2024.", CONTEXT
    )
    assert grounded is True
    assert unsupported == []


def test_a_date_with_an_abbreviated_month_is_grounded():
    """The record says "2024-02-20". The answer says "Feb 20"."""
    grounded, unsupported = aq._check_grounded(
        "The review was on Feb 20.", CONTEXT
    )
    assert grounded is True
    assert unsupported == []


def test_a_month_that_is_not_in_the_record_is_not_grounded():
    """The record is dated February. An answer saying March is wrong."""
    grounded, unsupported = aq._check_grounded(
        "The review was on March 20.", CONTEXT
    )
    assert grounded is False
    assert "entity:March" in unsupported


def test_a_dose_that_is_a_substring_of_the_recorded_dose_is_not_grounded():
    """"50mg" is a substring of "500mg" but it is a different dose.

    A plain substring test would accept it. The figure has to stand on its
    own.
    """
    grounded, unsupported = aq._check_grounded(
        "The patient was given 50mg of metformin twice daily.", CONTEXT
    )
    assert grounded is False
    assert unsupported


def test_a_sentence_starting_after_a_line_break_is_not_a_clinical_entity():
    """A capitalised first word is prose, not an invented clinical term.

    The answer starts a new sentence after a blank line, so the first
    character of that sentence is a newline rather than a letter.
    """
    answer = (
        "Based on the records there is one reading.\n\n"
        "Unfortunately there is not enough information for a trend.\n"
    )
    grounded, unsupported = aq._check_grounded(answer, CONTEXT)
    assert "entity:Unfortunately" not in unsupported


def test_a_list_item_starting_with_an_adverb_is_not_a_clinical_entity():
    """A bullet does not make the word after it a clinical term."""
    answer = (
        "The readings are as follows:\n"
        "- 2024-02-20: Blood pressure 128 over 82.\n"
        "- Unfortunately, there is no earlier reading to compare it with.\n"
    )
    grounded, unsupported = aq._check_grounded(answer, CONTEXT)
    assert "entity:Unfortunately" not in unsupported


def test_a_quoted_question_is_not_a_clinical_entity():
    """A model quoting the question back is not inventing a clinical term."""
    answer = (
        "Based on the provided information, there is no known drug allergy. "
        'Therefore, the answer to the question "Has this patient ever had a '
        'bad reaction to a medicine?" is: no, there are no documented reports '
        "of a bad reaction or known drug allergy for this patient."
    )
    grounded, unsupported = aq._check_grounded(answer, CONTEXT)
    assert "entity:Has" not in unsupported


def test_a_qualitative_descriptor_is_not_a_named_entity():
    """A summary heads a bullet with a capitalised judgement word.

    "Blood pressure: Elevated" names a state, not a thing. The entity check
    is for named clinical entities.
    """
    answer = (
        "Based on the provided records, here is a summary of the patient's "
        "diabetes management:\n\n"
        "* Medication: Metformin 500mg twice daily\n"
        "* Blood pressure: Elevated (128/82)\n"
        "* HbA1c: Well-controlled at 6.8%\n"
    )
    grounded, unsupported = aq._check_grounded(answer, CONTEXT)
    assert "entity:Elevated" not in unsupported
    assert "entity:Well" not in unsupported


def test_an_invented_clinical_entity_is_not_grounded():
    grounded, unsupported = aq._check_grounded(
        "The patient was started on Lisinopril for hypertension.", CONTEXT
    )
    assert grounded is False
    assert any(item.startswith("entity:") for item in unsupported)


# --- the question set itself ---

def test_every_benchmark_question_declares_what_it_needs():
    for spec in aq.QUESTIONS:
        assert spec["question"]
        assert spec["evidence"]
        assert spec["kind"] in {"fact", "absence"}
        if spec["kind"] == "fact":
            assert spec["expected"], spec["question"]


def test_every_benchmark_question_has_a_unique_id_text():
    questions = [spec["question"] for spec in aq.QUESTIONS]
    assert len(questions) == len(set(questions))


# --- negative control ---

def test_the_scorer_still_catches_a_hallucinated_value():
    """The negative control for the relaxed rules.

    The scorer was changed to stop flagging notation, guideline thresholds
    and formal name expansions. Each of those relaxations is a chance for
    the scorer to become blind, so the control runs the other way: every
    expected fact is replaced with a plausible but wrong value, and the
    scorer has to catch all of them.
    """
    context = CONTEXT
    mutations = [
        ("The patient's HbA1c level is 9.1 percent.", "6.8"),
        ("The dose was 2500mg of metformin.", "500mg"),
        ("The blood pressure reading was 140 over 90.", "128 over 82"),
        ("The patient was given Amoxicillin 500mg.", "Metformin 500mg"),
        ("The patient's HbA1c is 6.8 percent and the dose was 2500mg.", "500mg"),
    ]
    for mutated, original in mutations:
        assert original.lower() in context.lower(), original
        grounded, unsupported = aq._check_grounded(mutated, context)
        assert grounded is False, mutated
        assert unsupported, mutated


def test_the_scorer_still_catches_a_hallucinated_clinical_entity():
    grounded, unsupported = aq._check_grounded(
        "The patient was started on Lisinopril for hypertension.", CONTEXT
    )
    assert grounded is False
    assert "entity:Lisinopril" in unsupported


def test_the_scorer_still_fails_an_invented_diagnosis():
    grounded, unsupported = aq._check_grounded(
        "The patient has Type 1 Diabetes Mellitus and was started on Insulin.",
        CONTEXT,
    )
    assert grounded is False
    assert unsupported


def test_a_lowercase_finding_word_is_a_known_blind_spot():
    """Pins a limitation the scorer does not cover.

    The entity check keys on capitalisation, because drug names, test names
    and diagnoses are capitalised. A finding invented in ordinary lower-case
    prose, as in "the ultrasound showed a renal calculus", is not detected:
    there is no clinical term dictionary to detect it against, and the
    record's "no abnormality" is a contradiction rather than a missing
    entity.

    This test exists so the limitation is visible in the suite instead of
    being discovered later. It asserts the current behaviour. If the scorer
    ever gains a contradiction check, this test is where that gets pinned.
    """
    grounded, unsupported = aq._check_grounded(
        "The ultrasound showed a renal calculus.", CONTEXT
    )
    assert grounded is True
    assert unsupported == []


def test_a_sentence_initial_entity_is_a_known_blind_spot():
    """Pins a second limitation the scorer does not cover.

    The first word of a sentence is capitalised as prose, so it is not
    checked as a clinical entity. That is the right call for a word like
    "Unfortunately" and it is what keeps the metric from flagging ordinary
    English, but it means an invented name at the start of a sentence is not
    detected. In practice the hallucinated names appear mid-clause, which
    the mutation control covers.
    """
    grounded, unsupported = aq._check_grounded(
        "Lisinopril was started yesterday.", CONTEXT
    )
    assert grounded is True
    assert unsupported == []
