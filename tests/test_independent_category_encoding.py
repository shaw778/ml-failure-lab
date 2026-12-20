"""Tests for the independent-category-encoding case."""

import pytest

from ml_failure_lab.cases import independent_category_encoding as case


def test_bad_approach_produces_inconsistent_mappings():
    X_train, y_train, X_test, y_test = case.training_fixture()
    result = case.bad_approach(X_train, y_train, X_test, y_test)

    # Bad approach: independent fitting produces different mappings
    assert result["approach"] == "bad"
    # Train has categories ['a', 'b'] so 'b' maps to 1
    assert result["train_b_code"] == 1.0
    # Test has categories ['b', 'c'] so 'b' maps to 0 (different!)
    assert result["test_b_code"] == 0.0
    # Test 'c' maps to 1
    assert result["test_c_code"] == 1.0
    assert result["mapping_consistent"] is False
    assert result["train_categories"] == ["a", "b"]
    assert result["test_categories"] == ["b", "c"]

    with pytest.raises(ValueError, match="Category 'b' should map to 1 in test"):
        case.require_consistent_mapping(result)


def test_fixed_approach_produces_consistent_mappings():
    X_train, y_train, X_test, y_test = case.training_fixture()
    result = case.fixed_approach(X_train, y_train, X_test, y_test)

    # Fixed approach: single encoder fitted on train, reused for test
    assert result["approach"] == "fixed"
    # 'b' maps to 1 in both train and test
    assert result["train_b_code"] == 1.0
    assert result["test_b_code"] == 1.0
    # Unseen 'c' gets fallback -1
    assert result["test_c_code"] == -1.0
    assert result["mapping_consistent"] is True
    assert result["train_categories"] == ["a", "b"]
    assert result["test_categories"] == ["a", "b"]

    case.require_consistent_mapping(result)


def test_require_consistent_mapping_checks_b_code():
    X_train, y_train, X_test, y_test = case.training_fixture()
    result = case.fixed_approach(X_train, y_train, X_test, y_test)

    # Should pass
    case.require_consistent_mapping(result)

    # Modify to have wrong b code
    bad_result = dict(result)
    bad_result["train_b_code"] = 0.0
    with pytest.raises(ValueError, match="Category 'b' should map to 1 in training"):
        case.require_consistent_mapping(bad_result)


def test_require_consistent_mapping_checks_c_code():
    X_train, y_train, X_test, y_test = case.training_fixture()
    result = case.fixed_approach(X_train, y_train, X_test, y_test)

    # Modify to have wrong c code
    bad_result = dict(result)
    bad_result["test_c_code"] = 1.0
    with pytest.raises(ValueError, match="Unseen category 'c' should map to -1"):
        case.require_consistent_mapping(bad_result)
