"""Tests for the independent-shuffling case."""

import numpy as np
import pytest

from ml_failure_lab.cases import independent_shuffling as case


def test_bad_approach_inflates_accuracy_and_is_rejected():
    result = case.report("bad")
    # Bad approach should show inflated accuracy significantly above chance
    assert result["mean_accuracy"] > 0.6  # Typically 0.70-0.80
    assert result["inflated"] is True
    assert result["chance_baseline"] == 0.5

    with pytest.raises(ValueError, match="significantly above chance baseline"):
        case.verify("bad")


def test_fixed_approach_collapses_to_chance_and_meets_requirement():
    result = case.report("fixed")
    # Fixed approach should collapse to chance baseline
    assert result["mean_accuracy"] == pytest.approx(0.5, abs=0.15)
    assert result["inflated"] is False
    assert result["chance_baseline"] == 0.5

    case.verify("fixed")


def test_different_random_seeds_collapse_to_chance():
    # Test with different random seeds to ensure robustness
    for seed in [123, 456, 789]:
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(200, 50))
        y = np.array([0] * 100 + [1] * 100)
        rng.shuffle(y)

        result = case.report("fixed", X=X, y=y)
        assert result["mean_accuracy"] == pytest.approx(0.5, abs=0.15)
        assert not result["inflated"]
        case.require_chance_baseline(result)


def test_invalid_input_dimensions_are_rejected():
    with pytest.raises(ValueError, match="X must be 2D"):
        case.report("fixed", X=np.array([1.0, 2.0]), y=np.array([0, 1]))
    with pytest.raises(ValueError, match="same length"):
        case.report("fixed", X=np.array([[1.0], [2.0]]), y=np.array([0, 1, 2]))


def test_mismatched_accuracy_raises_in_require():
    invalid_result = {
        "mean_accuracy": 0.8,
        "chance_baseline": 0.5,
    }
    with pytest.raises(ValueError, match="significantly above chance baseline"):
        case.require_chance_baseline(invalid_result)
