from scripts.analyze_leak_causes import (
    CAUSE_ASR_ERROR,
    CAUSE_DETECTION_MISS,
    CAUSE_EVAL_RESTORATION,
    CAUSE_PARTIAL_REDACTION,
    CAUSE_TIME_ALIGNMENT,
    classify_leak_cause,
    contains_gold,
    coverage_ratio,
)
import pytest


def _gold(**overrides):
    gold = {
        "surface": "96,000원",
        "canonical": "96000",
        "is_number": True,
        "subtype": "premium",
        "time_start": 1.0,
        "time_end": 2.0,
    }
    gold.update(overrides)
    return gold


def test_number_normalization_matches_spacing_and_korean_numerals():
    assert contains_gold(_gold(), "보험료는 96 ,000원이에요.")
    assert contains_gold(
        _gold(surface="구만 육천 원"),
        "보험료는 96 ,000원이에요.",
    )
    assert not contains_gold(_gold(), "보험료는 95,000원이에요.")


def test_coverage_uses_interval_union_not_sum():
    intervals = [
        {"start": 0.9, "end": 1.6},
        {"start": 1.5, "end": 2.1},
    ]
    assert coverage_ratio(1.0, 2.0, intervals) == 1.0


def test_classify_asr_misrecognition_and_detection_miss():
    detection = []
    intervals = []
    cause, ratio, flags = classify_leak_cause(
        _gold(surface="갑상선암", canonical="갑상선암", is_number=False, subtype="disease"),
        detection,
        intervals,
        "갑상선안 진단을 받았어요.",
    )
    assert cause == CAUSE_ASR_ERROR and ratio == 0.0 and not flags["pipeline_contains"]

    cause, _, flags = classify_leak_cause(
        _gold(surface="갑상선암", canonical="갑상선암", is_number=False, subtype="disease"),
        detection,
        intervals,
        "갑상선암 진단을 받았어요.",
    )
    assert cause == CAUSE_DETECTION_MISS and flags["pipeline_contains"]


def test_classify_time_alignment_partial_and_evaluation_restoration():
    gold = _gold()
    matching_detection = [{"text": "96,000원", "time_start": 3.0, "time_end": 4.0}]

    cause, ratio, _ = classify_leak_cause(
        gold,
        matching_detection,
        [{"start": 1.0, "end": 1.3}],
        "보험료는 96,000원이에요.",
    )
    assert cause == CAUSE_TIME_ALIGNMENT
    assert ratio == pytest.approx(0.3)

    cause, ratio, _ = classify_leak_cause(
        gold,
        matching_detection,
        [{"start": 1.0, "end": 1.7}],
        "보험료는 96,000원이에요.",
    )
    assert cause == CAUSE_PARTIAL_REDACTION
    assert ratio == pytest.approx(0.7)

    cause, ratio, _ = classify_leak_cause(
        gold,
        matching_detection,
        [{"start": 1.0, "end": 2.0}],
        "보험료는 96,000원이에요.",
    )
    assert cause == CAUSE_EVAL_RESTORATION
    assert ratio == 1.0
