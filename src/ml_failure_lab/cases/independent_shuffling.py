"""Independent shuffling of features and labels breaks feature/label pairing."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


def training_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate features and labels with a known relationship.

    Features X have a predictive relationship with labels y.
    Returns X, y, and the original row indices for verification.
    """
    rng = np.random.default_rng(42)
    # 200 samples, 10 informative features
    X = rng.normal(size=(200, 10))
    # Labels depend on first feature: y = 1 if X[:, 0] > 0 else 0
    y = (X[:, 0] > 0).astype(int)
    # Original row indices for verification
    row_ids = np.arange(len(X))
    return X, y, row_ids


def bad_approach(X: np.ndarray, y: np.ndarray) -> dict:
    """Independently shuffle features and labels - BREAKS pairing.

    This destroys the true relationship between X and y by applying
    different random permutations to each.
    """
    rng = np.random.default_rng(123)
    # Bad: independently shuffle X and y with DIFFERENT permutations
    X_shuffled = rng.permuted(X, axis=0)
    y_shuffled = rng.permuted(y, axis=0)

    # Train on broken pairing - should get chance accuracy
    model = LogisticRegression(random_state=42, max_iter=1000)
    scores = cross_val_score(model, X_shuffled, y_shuffled, cv=5, scoring="accuracy")

    return {
        "approach": "bad",
        "cv_accuracies": [round(float(s), 4) for s in scores],
        "mean_accuracy": round(float(np.mean(scores)), 4),
        "chance_baseline": 0.5,
        "pairing_broken": True,
    }


def fixed_approach(X: np.ndarray, y: np.ndarray, row_ids: np.ndarray) -> dict:
    """Use shared shuffle - PRESERVES feature/label pairing.

    Apply the SAME permutation to X, y, and row_ids to maintain
    the correct feature/label relationship.
    """
    rng = np.random.default_rng(123)
    # Fixed: use SHARED permutation for X, y, and row_ids
    indices = rng.permutation(len(X))
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    row_ids_shuffled = row_ids[indices]

    # Verify pairing preserved: row_ids should match original order after inverse permutation
    inverse_indices = np.argsort(indices)
    pairing_verified = np.array_equal(row_ids_shuffled[inverse_indices], row_ids)

    # Train on correctly paired data - should get high accuracy
    model = LogisticRegression(random_state=42, max_iter=1000)
    scores = cross_val_score(model, X_shuffled, y_shuffled, cv=5, scoring="accuracy")

    return {
        "approach": "fixed",
        "cv_accuracies": [round(float(s), 4) for s in scores],
        "mean_accuracy": round(float(np.mean(scores)), 4),
        "chance_baseline": 0.5,
        "pairing_verified": pairing_verified,
    }


def require_pairing_preserved(result: dict) -> None:
    """Verify that feature/label pairing is preserved (accuracy significantly above chance)."""
    mean_acc = result["mean_accuracy"]
    pairing_ok = result.get("pairing_verified", False)

    # Requirement: accuracy must be significantly above chance (pairing preserved)
    if mean_acc <= 0.5 + 0.1:  # Not significantly above chance
        raise ValueError(
            f"Mean accuracy {mean_acc:.4f} not significantly above chance baseline 0.5. "
            f"Feature/label pairing must be preserved during shuffling."
        )

    # Also verify pairing explicitly for fixed approach
    if result["approach"] == "fixed" and not pairing_ok:
        raise ValueError("Row ID pairing verification failed - feature/label pairing broken")


def run() -> dict:
    X, y, row_ids = training_fixture()

    bad_result = bad_approach(X, y)
    fixed_result = fixed_approach(X, y, row_ids)

    return {
        "case": "independent-shuffling",
        "question": (
            "Does independent shuffling of features and labels break the "
            "feature/label pairing, and does a shared shuffle preserve it?"
        ),
        "measurements": [bad_result, fixed_result],
        "requirement": (
            "Feature/label pairing must be preserved during shuffling "
            "(accuracy significantly above chance baseline)."
        ),
        "interpretation": (
            "The bad approach applies different random permutations to X and y, "
            "destroying the true feature/label relationship and yielding chance accuracy. "
            "The fixed approach uses a single shared permutation for X, y, and row IDs, "
            "preserving the relationship and enabling correct model evaluation."
        ),
        "limitation": (
            "This case demonstrates the importance of maintaining feature/label alignment "
            "during data shuffling. Real-world scenarios include train/test splitting, "
            "cross-validation, and data augmentation where pairing must be preserved."
        ),
    }


def verify(approach: str) -> None:
    X, y, row_ids = training_fixture()

    if approach == "bad":
        result = bad_approach(X, y)
        # Bad approach breaks pairing -> chance accuracy -> violates requirement
        require_pairing_preserved(result)
    elif approach == "fixed":
        result = fixed_approach(X, y, row_ids)
        # Fixed approach preserves pairing -> high accuracy -> meets requirement
        require_pairing_preserved(result)
    else:
        raise ValueError("Choose 'bad' or 'fixed'.")
