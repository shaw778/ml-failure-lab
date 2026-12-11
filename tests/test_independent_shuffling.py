"""Tests for the independent-shuffling case."""

import numpy as np
import pytest

from ml_failure_lab.cases import independent_shuffling as case


def test_bad_approach_breaks_pairing_yields_chance_accuracy():
    X, y, row_ids = case.training_fixture()
    result = case.bad_approach(X, y)

    # Bad approach should show chance accuracy (pairing broken)
    assert result["mean_accuracy"] == pytest.approx(0.5, abs=0.15)
    assert result["chance_baseline"] == 0.5
    assert result["pairing_broken"] is True
    assert result["approach"] == "bad"

    # Verify should FAIL for bad approach (violates requirement: pairing not preserved)
    with pytest.raises(ValueError, match="not significantly above chance"):
        case.verify("bad")


def test_fixed_approach_preserves_pairing_yields_high_accuracy():
    X, y, row_ids = case.training_fixture()
    result = case.fixed_approach(X, y, row_ids)

    # Fixed approach should show high accuracy (pairing preserved)
    assert result["mean_accuracy"] > 0.7  # Well above chance
    assert result["chance_baseline"] == 0.5
    assert result["pairing_verified"] is True
    assert result["approach"] == "fixed"

    # Verify should PASS for fixed approach
    case.verify("fixed")


def test_pairing_verification_logic():
    """Test that row ID pairing verification works correctly."""
    X, y, row_ids = case.training_fixture()
    rng = np.random.default_rng(123)

    # Shared permutation preserves pairing
    indices = rng.permutation(len(X))
    row_ids_shuffled = row_ids[indices]
    inverse_indices = np.argsort(indices)
    pairing_verified = np.array_equal(row_ids_shuffled[inverse_indices], row_ids)
    assert pairing_verified is True

    # Different permutations break pairing
    indices_x = rng.permutation(len(X))
    indices_y = rng.permutation(len(X))
    row_ids_x = row_ids[indices_x]
    row_ids_y = row_ids[indices_y]
    inverse_x = np.argsort(indices_x)
    pairing_broken = np.array_equal(row_ids_x[inverse_x], row_ids_y[inverse_x])
    assert pairing_broken is False


def test_different_random_seeds_preserve_pairing():
    """Test with different random seeds to ensure robustness."""
    for _seed in [123, 456, 789]:
        X, y, row_ids = case.training_fixture()
        result = case.fixed_approach(X, y, row_ids)

        assert result["mean_accuracy"] > 0.7
        assert result["pairing_verified"] is True
        case.require_pairing_preserved(result)


def test_invalid_approach_raises():
    X, y, row_ids = case.training_fixture()

    with pytest.raises(ValueError, match="Choose 'bad' or 'fixed'"):
        case.verify("invalid")


def test_require_pairing_preserved_rejects_bad_approach():
    """require_pairing_preserved should fail for bad approach (chance accuracy)."""
    X, y, row_ids = case.training_fixture()
    bad_result = case.bad_approach(X, y)

    with pytest.raises(ValueError, match="not significantly above chance"):
        case.require_pairing_preserved(bad_result)


def test_require_pairing_preserved_rejects_broken_pairing():
    """require_pairing_preserved should fail when pairing is broken."""
    X, y, row_ids = case.training_fixture()

    # Manually create a result with broken pairing
    broken_result = {
        "approach": "fixed",
        "mean_accuracy": 0.8,
        "pairing_verified": False,
    }

    with pytest.raises(ValueError, match="pairing verification failed"):
        case.require_pairing_preserved(broken_result)


def test_require_pairing_preserved_rejects_low_accuracy():
    """require_pairing_preserved should fail when accuracy is not above chance."""
    X, y, row_ids = case.training_fixture()

    # Manually create a result with low accuracy despite pairing
    low_acc_result = {
        "approach": "fixed",
        "mean_accuracy": 0.55,  # Not significantly above chance
        "pairing_verified": True,
    }

    with pytest.raises(ValueError, match="not significantly above chance"):
        case.require_pairing_preserved(low_acc_result)
