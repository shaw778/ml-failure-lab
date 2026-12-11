# Independent shuffling

## Question and prerequisites

Does independent shuffling of features and labels break the feature/label pairing, and does a shared shuffle preserve it? This case demonstrates that applying different random permutations to features (X) and labels (y) destroys their relationship, while using a single shared permutation preserves it. You need basic familiarity with NumPy array indexing, cross-validation, and scikit-learn to follow this example.

## Original synthetic input

The training fixture generates 200 samples with 10 informative features drawn from a standard normal distribution. Labels have a known relationship with the first feature:

$$X \sim \mathcal{N}(0, 1)^{200 \times 10}, \quad y = \mathbb{1}(X[:, 0] > 0)$$

The true relationship is strong: a model using the first feature alone should achieve near-perfect accuracy.

## Misleading operation and correction

In the incorrect workflow, features and labels are shuffled **independently** with different random permutations:

```python
rng = np.random.default_rng(123)
X_shuffled = rng.permuted(X, axis=0)  # Permutation A
y_shuffled = rng.permuted(y, axis=0)  # Permutation B (different!)
```

This destroys the feature/label pairing. Row i in `X_shuffled` no longer corresponds to row i in `y_shuffled`. A model trained on this data learns nothing useful and yields chance accuracy (~0.50 for balanced binary classification).

The correction uses a **single shared permutation** for both X and y (and row IDs for verification):

```python
rng = np.random.default_rng(123)
indices = rng.permutation(len(X))  # Single shared permutation
X_shuffled = X[indices]
y_shuffled = y[indices]
row_ids_shuffled = row_ids[indices]

# Verify pairing preserved
inverse_indices = np.argsort(indices)
assert np.array_equal(row_ids_shuffled[inverse_indices], row_ids)
```

Now the feature/label relationship is maintained. A model trained on correctly paired data achieves high accuracy (typically >0.90).

## Run and verification

```text
python -m ml_failure_lab run independent-shuffling
python -m ml_failure_lab verify independent-shuffling --approach bad
python -m ml_failure_lab verify independent-shuffling --approach fixed
```

The `bad` verification exits with code 0 when accuracy is at chance baseline (~0.50), confirming pairing is broken. The `fixed` verification exits with code 0 when accuracy is significantly above chance and row ID pairing is verified. Tests verify that the fixed approach yields high accuracy and verified pairing across multiple random seeds.

## Limits and reference

This case demonstrates the importance of maintaining feature/label alignment during data shuffling. Real-world scenarios include train/test splitting, cross-validation, and data augmentation where pairing must be preserved.

Reference: [Common pitfalls and recommended practices in scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html).