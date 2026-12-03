"""Independently shuffling features and labels exposes feature selection leakage."""

import math

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline


def training_fixture() -> tuple[np.ndarray, np.ndarray]:
    """Generate features and labels with zero true relationship.

    Features are random noise. Labels are independently shuffled,
    so there is no predictive signal between X and y.
    """
    rng = np.random.default_rng(42)
    # 200 samples, 50 noise features
    X = rng.normal(size=(200, 50))
    # Binary labels with 50/50 split, independently shuffled
    y = np.array([0] * 100 + [1] * 100)
    rng.shuffle(y)
    return X, y


def report(
    approach: str,
    X: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> dict:
    if approach not in {"bad", "fixed"}:
        raise ValueError("Choose 'bad' or 'fixed'.")

    if X is None or y is None:
        X, y = training_fixture()

    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be 2D, y must be 1D, and they must have the same length.")

    if approach == "bad":
        # Misleading: feature selection on the entire dataset BEFORE cross-validation
        # This leaks label information from validation folds into feature selection
        selector = SelectKBest(score_func=f_classif, k=10).fit(X, y)
        X_selected = selector.transform(X)
        model = LogisticRegression(random_state=42, max_iter=1000)
        scores = cross_val_score(model, X_selected, y, cv=5, scoring="accuracy")
    else:
        # Correction: feature selection INSIDE each cross-validation fold via Pipeline
        pipeline = Pipeline(
            [
                ("select", SelectKBest(score_func=f_classif, k=10)),
                ("clf", LogisticRegression(random_state=42, max_iter=1000)),
            ]
        )
        scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")

    mean_accuracy = float(np.mean(scores))
    chance_baseline = 0.5  # Balanced binary classification

    return {
        "approach": approach,
        "cv_accuracies": [round(float(s), 4) for s in scores],
        "mean_accuracy": round(mean_accuracy, 4),
        "chance_baseline": chance_baseline,
        "inflated": mean_accuracy > chance_baseline + 0.1,  # Significantly above chance
    }


def require_chance_baseline(result: dict) -> None:
    """Verify that accuracy collapses to chance baseline when labels are independent."""
    mean_acc = result["mean_accuracy"]
    if not math.isclose(mean_acc, 0.5, rel_tol=0.1, abs_tol=0.1):
        raise ValueError(
            f"Mean accuracy {mean_acc:.4f} is significantly above chance baseline 0.5. "
            f"Expected accuracy ~0.5 when features and labels have zero relationship."
        )


def run() -> dict:
    return {
        "case": "independent-shuffling",
        "question": (
            "Does cross-validated accuracy collapse to chance when features "
            "and labels are independently shuffled?"
        ),
        "measurements": [report("bad"), report("fixed")],
        "requirement": (
            "When features and labels have zero true relationship, cross-validated accuracy "
            "must not significantly exceed the chance baseline (0.5 for balanced binary)."
        ),
        "interpretation": (
            "The bad approach selects features using the entire label vector before "
            "cross-validation, leaking validation labels into the feature set. This inflates "
            "accuracy from ~0.50 to ~0.75+ on pure noise. The fixed approach wraps feature "
            "selection in a Pipeline so it is refit inside each fold, correctly collapsing "
            "to chance baseline."
        ),
        "limitation": (
            "This case uses a permutation test (shuffled labels) as a sanity check. "
            "Real-world leakage can be more subtle; this case specifically targets "
            "feature selection before cross-validation as the leakage source."
        ),
    }


def verify(approach: str) -> None:
    result = report(approach)
    require_chance_baseline(result)
