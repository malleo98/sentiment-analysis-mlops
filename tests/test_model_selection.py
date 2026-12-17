"""Check candidate recommendations without loading any model weights."""

import pytest

from scripts.run_pipeline_step import compare_models


@pytest.mark.parametrize(
    ("current", "candidate", "expected"),
    [
        (0.8982, 0.8251, "keep_current"),  # Original TweetEval experiment.
        (0.80, 0.80, "keep_current"),
        (0.80, 0.81999, "keep_current"),  # Display rounding must not trigger review.
        (0.80, 0.82, "review_candidate"),
        (0.80, 0.85, "review_candidate"),
    ],
)
def test_candidate_decision(current, candidate, expected):
    """Apply the absolute macro-F1 threshold, including its boundary."""
    sample = {"validation_file": "validation.json", "example_count": 30}
    result = compare_models(
        {**sample, "macro_f1": current}, {**sample, "macro_f1": candidate}
    )

    assert result["decision"] == expected
    assert result["macro_f1_delta"] == pytest.approx(candidate - current)
    assert result["minimum_gain"] == 0.02


@pytest.mark.parametrize(
    "change",
    [
        {"validation_file": "other.json"},
        {"example_count": 29},
        {"macro_f1": float("nan")},
    ],
)
def test_invalid_comparisons_fail(change):
    """Reject mismatched samples or invalid metrics before making a decision."""
    baseline = {
        "validation_file": "validation.json",
        "example_count": 30,
        "macro_f1": 0.8,
    }
    with pytest.raises(ValueError):
        compare_models(baseline, {**baseline, **change})
