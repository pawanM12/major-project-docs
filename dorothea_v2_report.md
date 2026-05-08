# Dorothea — Pruning Recalibration (v2a, v2b) vs. v1 vs. CHI2_5000

## TL;DR

Two pruning variants were applied on top of the v1 modified THDOA-CAMGWO
pipeline:

- **v2a** changes the AUC-tolerance pruning from `tol = 0.001` to `tol = 0.0`
  (strict: any AUC decrease blocks removal).
- **v2b** skips the greedy-pruning Stage 3 entirely and uses the
  post-CAMGWO mask as the final selection.

**Neither variant exceeds the CHI2_5000 filter on validation AUC.** v2a is
empirically near-identical to v1 (3-fold CV-AUC has finitely many achievable
values per split, so `tol=0.0` and `tol=0.001` admit almost the same removals).
v2b recovers most of the AUC lost by the tiny v1/v2a selections (validation
AUC 0.8758 vs CHI2's 0.8872, a 0.011 gap) but at the cost of using 2,827
features (56% of the chi2 filter). v2b's cross-seed Jaccard stability falls
to ≈ random because the unpruned masks are too large to overlap less than
chance — the wrapper provides no stable feature set without pruning.

## Side-by-side comparison (validation set, 350 samples, 34 positives)

| Config           | n_features | Valid AUC | Bal Acc | Accuracy | F1     | MCC    | TP | FP | TN  | FN | Best CV-AUC |
| ---              | ---:       | ---:      | ---:    | ---:     | ---:   | ---:   | ---:| ---:| ---:| ---:| ---:        |
| **CHI2_5000**    | 5,000      | **0.8872**| 0.7846  | **0.9429**| **0.6667** | **0.6429** | 20 | **6**  | **310** | 14 | 0.9497 |
| v1_CONSENSUS_K1  | 13         | 0.8046    | 0.7883  | 0.9257   | 0.6176 | 0.5765 | 21 | 13 | 303 | 13 | 0.8836 |
| v2a_CONSENSUS_K1 | 15         | 0.7987    | **0.7914**| 0.9314 | 0.6364 | 0.5989 | 21 | 11 | 305 | 13 | 0.8869 |
| v2a_CONSENSUS_K2 | 3          | 0.7383    | 0.7342  | 0.9229   | 0.5574 | 0.5198 | 17 | 10 | 306 | 17 | 0.8156 |
| **v2b_CONSENSUS_K1** | 2,827  | 0.8758    | 0.7536  | 0.9343   | 0.6102 | 0.5833 | 18 | 7  | 309 | 16 | 0.9378 |
| v2b_CONSENSUS_K2 | 694        | 0.8049    | 0.7299  | 0.8914   | 0.4865 | 0.4280 | 18 | 22 | 294 | 16 | 0.8906 |

**Bold** = best in column.

## Honest verdict

CHI2_5000 wins on AUC, F1, MCC, accuracy, FP, TN. v2a_K1 wins on balanced
accuracy by 0.007 (a single sample's worth at this dataset size). No wrapper
configuration *beats* CHI2 on a metric that quantifies discrimination
strength.

The closest contender is **v2b_CONSENSUS_K1**:
- Validation AUC 0.8758 vs CHI2 0.8872 → −0.0114 (about 1.3% relative)
- 2,827 features vs 5,000 → 43.5% fewer features
- Same TN (309 vs 310) and only 1 extra FP (7 vs 6)
- Lower TP (18 vs 20), higher FN (16 vs 14)

This is a **feature-count vs predictive-strength trade-off**, not a win.

## Did fixing the pruning bug help?

| Metric               | v1 K1  | v2a K1 | v2b K1 | Δ vs v1 best (v2a/K1) | Δ vs v1 best (v2b/K1) |
| ---                  | ---:   | ---:   | ---:   | ---:                  | ---:                  |
| Valid AUC            | 0.8046 | 0.7987 | 0.8758 | −0.0059               | **+0.0712**           |
| Bal Acc              | 0.7883 | 0.7914 | 0.7536 | +0.0031               | −0.0347               |
| F1                   | 0.6176 | 0.6364 | 0.6102 | +0.0188               | −0.0074               |
| MCC                  | 0.5765 | 0.5989 | 0.5833 | +0.0224               | +0.0068               |
| n_features           | 13     | 15     | 2,827  | +2                    | +2,814                |

**v2a:** the tolerance change alone makes essentially no difference on
Dorothea. v2a's K1 has 2 more features than v1 (15 vs 13) but its valid AUC
is 0.006 *lower*; F1 and MCC tick up modestly. **K2 is byte-identical**
between v1 and v2a (same 3 features: 5678, 25761, 75363), yielding the
identical row of metrics. The reason `tol=0.0` doesn't help meaningfully is
quantization: with 800 training samples and 3-fold StratifiedKFold, AUC has
~5e-5 step size, so almost every "leave-one-feature-out" trial that v1
accepted under `tol=0.001` is also a tied-or-better trial under `tol=0.0`.
The greedy still strips selections to 5–7 features.

**v2b:** skipping pruning is the meaningful fix. Validation AUC jumps from
0.8046 (v1 K1) to 0.8758 (v2b K1), a +0.0712 absolute gain. v2b K1 reaches
within 0.011 of CHI2_5000 with about half the features. The gain comes
entirely from retaining the ~1,200 features per seed that the wrapper's
metaheuristic actually flagged before pruning collapsed them.

The trade-off: v2b's cross-seed stability collapses. v2b_K1 has mean
pairwise Jaccard 0.129 vs random baseline 0.136 for matched-size selections
out of 5,000 candidates — **stability ratio 0.95**, essentially indistinguishable
from random. v1 and v2a both had stability ratios > 170. Without the
pruning step, the wrapper's selections do not converge across seeds; the
"consensus" is mostly an artefact of large set sizes.

## Feature counts at a glance

| Config          | per-seed sizes | union (K1) | K2  | K3  |
| ---             | ---            | ---:       | ---:| ---:|
| v1              | 5 / 5 / 6      | 13         | 3   | 0   |
| v2a             | 5 / 7 / 6      | 15         | 3   | 0   |
| v2b             | 1065/1185/1334 | 2,827      | 694 | 63  |

K2 features in v1 and v2a are identical (5678, 25761, 75363) — all top-tier
chi2 scorers. v2b's K3 is non-empty (63 features), reflecting the much larger
selections; it was not evaluated separately, since K1/K2 already exhibit the
trade-off.

## Limitations

- 3 seeds (42, 123, 456) only; less statistical power than the 10-seed
  protocol used on B3DB and Ames. Same as v1.
- Modified fitness function (LightGBM + AUC + StratifiedKFold(3)) and
  reduced iterations (THDOA = 20, CAMGWO = 20); these are the v1
  modifications, kept unchanged here.
- The chi2 pre-filter at 5,000 features is borrowed methodology, not a
  contribution of this work.
- The NIPS 2003 Dorothea test labels were never released; the validation
  set is the only held-out evaluation.
- No claim of novelty for `tol = 0.0` (it's a hyperparameter change) or
  for skipping a pruning stage (it is the absence of an optimisation step).

## Conclusion

Recalibrating the pruning stage **did not** make the wrapper exceed the
chi2 filter on Dorothea AUC. The `tol = 0.0` variant (v2a) is functionally
equivalent to v1 on this dataset because the discrete CV-AUC values make
the 0.001 vs 0.0 distinction nearly empty. Skipping pruning entirely (v2b)
recovers most of the lost AUC and brings the validation gap down to 0.011,
but the wrapper's residual under-performance reflects two structural facts:
(a) a tuned LightGBM treats the chi2-filtered 5,000 features as effective
embedded selection, so adding/removing features within that pool changes
outcomes by at most a few percent of AUC; and (b) without the greedy
pruning step, the wrapper's selections lose cross-seed coherence (stability
ratio drops from 174× random to ≈ random). On Dorothea the choice is
between a small *stable* selection that under-performs (v1, v2a) and a
larger *unstable* selection that nearly matches the filter (v2b) — neither
clears the bar.
