# Step 3 — PWCCA Implementation and Tests

**Status:** DONE, 2026-10-28. All 7 synthetic tests pass.
**Code:**
- `layerwise_cca/lwcca/pwcca.py` (written from scratch in NumPy, float64)
- tests: `layerwise_cca/tests/test_pwcca.py`

**Command:** `python tests/test_pwcca.py`

## 1. Definitions
Notation:
- **X** (n × d₁): a model layer.
- **Y** (n × d₂): the property view, one of: layer-0 features, log-mel, one-hot phone, or one-hot word.
- Train items are used for fitting. Dev and test items are held out.

**Fit (train only):**
1. Centre X and Y with their train means. Compute the covariances C_xx, C_yy, C_xy (divided by n−1).
2. Regularise: C̃_xx = C_xx + ε_x · (tr(C_xx)/d₁) · I, and likewise C̃_yy with ε_y.
   - ε is scaled by the mean eigenvalue, so a single ε grid works for every layer. Raw activation scales differ by orders of magnitude between the CNN, the transformer, and the mel features.
   - Without regularisation, one-hot Y is always singular: after centring, its columns sum to 0.
3. Whiten and decompose: M = C̃_xx^{-1/2} C_xy C̃_yy^{-1/2} = U S Vᵀ.
4. Canonical directions: A = C̃_xx^{-1/2} U[:, :k] and B = C̃_yy^{-1/2} V[:, :k], with k = min(d₁, d₂).
   - Inverse square roots are computed by `eigh`, with eigenvalues floored at 1e-12·λ_max.

**Score on held-out data (dev or test). The directions are not refit:**
1. Canonical variates: u_i = X a_i and v_i = Y b_i. Canonical correlations: ρ_i = corr(u_i, v_i).
   - ρ_i is **signed**. A direction that does not generalise can score negative and pull the mean down. Taking |ρ| would reward overfitting.
2. Projection weights (Morcos et al., 2018), computed on the **lower-dimensional view W** (X on a tie):
   - P = orthonormal basis (QR) of W's held-out canonical variates;
   - α_i = Σ_j |⟨p_i, w_j⟩| over W's centred units, then normalise so that Σα = 1.
   - A direction that accounts for more of the raw activation gets more weight.
3. **PWCCA = Σ_i α_i ρ_i.** It is at most 1.

**Model selection:** compute the dev PWCCA for all 6 × 6 pairs (ε_x, ε_y) ∈ {1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1}². Keep the pair with the best dev score and report the **test** PWCCA for that pair. Covariances and whitening matrices are cached, so the 36 fits per run cost one covariance computation plus 36 SVDs.

**Which view is weighted** (follows the reference code `cca_core.compute_pwcca`, which weights the view with fewer dimensions):
| Experiment | X (dim) | Y (dim) | Weighted view |
|---|---|---|---|
| intra | layer l (768) | layer 0 (768) | X, the model layer (tie) |
| mel | C_i or T_l (512/768) | log-mel (80) | Y, mel |
| phone | layer l (768) | one-hot (39) | Y, labels |
| word | layer l (768) | one-hot (500) | Y, labels |

## 1b. Revision history
| Rev | Change | Why |
|---|---|---|
| 1 | weights = Σ_j \|corr(u_i, x_j)\| on X always; ε grid {1e-6 … 1e-1} | first implementation |
| 1.1 | ε grid extended up to 1 | ε_x = 0.1 (the grid edge) was picked in about 1/3 of the runs |
| **2** | Morcos projection weights on the smaller view; ε grid {1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1} | match the definition in the authors' reference code (read for cross-checking only; nothing copied). Rev-1 results are kept in `layerwise_cca/results_v0_superseded/` |

## 1c. Deliberate differences from the reference code
- **ε scaling:** the reference divides each covariance by its max absolute entry and searches ε ∈ [1e-11, 1e-5]. We scale ε by the mean eigenvalue and search a wider grid. The intent is the same: a small ridge chosen on dev.
- **Weights:** the reference computes the weights from the *first k units only* of the weighted view, after adding the means back to the directions. That looks like an artefact, so we use the textbook Morcos definition over all centred units.
- **Pruning:** the reference also prunes low-variance units (`remove_small`). We do not; the ridge handles it.

## 2. Unit tests (synthetic data)
| Test | What it checks | Result |
|---|---|---|
| `rotation_gives_one` | Y = random rotation of X gives a test PWCCA > 0.999 | PASS |
| `independent_gives_zero` | independent X and Y give \|test PWCCA\| < 0.1 (no overfitting leaks into test) | PASS |
| `known_correlations_recovered` | planted ρ = (0.9, 0.6, 0.3) are recovered within ±0.01 | PASS |
| `invariant_to_linear_transform_of_x` | top canonical correlation is unchanged when X is replaced by XM | PASS |
| `matches_sklearn_top_correlation` | agrees with `sklearn.cross_decomposition.CCA` within 1e-3 | PASS |
| `one_hot_labels_score_between_0_and_1` | class-clustered X vs one-hot Y gives > 0.5; random X gives < 0.1 | PASS |
| `score_on_training_data_with_tiny_eps_matches_svd` | correlations of the projections equal the singular values | PASS |

## 3. Differences from the existing `scripts/03_compute_pwcca.py`
That script compares clean and degraded activations. It fits and scores on the **same** data, has no dev/test split, and uses a fixed regulariser. The new module adds the held-out protocol the paper requires. The old script was not modified.
