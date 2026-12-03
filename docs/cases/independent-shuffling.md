# Independent shuffling

## Question and prerequisites

Does cross-validated accuracy collapse to chance when features and labels are independently shuffled? This case demonstrates a permutation test: if you shuffle labels independently of features, there is zero true predictive relationship. Any accuracy significantly above the chance baseline (0.5 for balanced binary classification) indicates information leakage. You need basic familiarity with cross-validation, feature selection, and scikit-learn Pipelines to follow this example.

## Original synthetic input

The training fixture generates 200 samples with 50 noise features drawn from a standard normal distribution. Labels are binary (0 and 1, balanced 100/100) and independently shuffled, so there is **no relationship** between any feature and the label:

$$X \sim \mathcal{N}(0, 1)^{200 \times 50}, \quad y \text{ is a random permutation of } [0]^{100} + [1]^{100}$$

The true relationship is zero. Any model evaluated properly should yield accuracy no better than random guessing (0.50).

## Misleading operation and correction

In the incorrect workflow, feature selection is applied to the **entire dataset before cross-validation**:

```python
selector = SelectKBest(score_func=f_classif, k=10).fit(X, y)  # Leaks!
X_selected = selector.transform(X)
scores = cross_val_score(model, X_selected, y, cv=5)
```

With 50 noise features and 200 samples, random chance guarantees that some features will exhibit spurious correlation with the shuffled labels across the full dataset. By selecting the "best" features globally using the entire label vector, you use information from the validation folds to decide what inputs the training model sees. A classifier trained on these pre-selected features yields inflated accuracy (typically 0.70–0.80) even though the labels are completely randomized.

The correction wraps feature selection inside a `Pipeline` so it is refit inside each cross-validation fold:

```python
pipeline = Pipeline(
    [
        ("select", SelectKBest(score_func=f_classif, k=10)),
        ("clf", LogisticRegression(random_state=42, max_iter=1000)),
    ]
)
scores = cross_val_score(pipeline, X, y, cv=5)
```

Now the feature selector sees only the training fold's labels. Accuracy correctly collapses to the chance baseline (~0.50).

## Run and verification

```text
python -m ml_failure_lab run independent-shuffling
python -m ml_failure_lab verify independent-shuffling --approach bad
python -m ml_failure_lab verify independent-shuffling --approach fixed
```

The `bad` verification exits with code 1, reporting that mean accuracy (e.g., 0.74) significantly exceeds the chance baseline 0.5. The `fixed` verification exits with code 0. Tests verify that the fixed approach yields accuracy within tolerance of 0.5 across multiple random seeds.

## Limits and reference

This case uses a permutation test (shuffled labels) as a sanity check for data leakage. Real-world leakage can be more subtle; this case specifically targets feature selection before cross-validation as the leakage source.

Reference: [Common pitfalls and recommended practices in scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html).