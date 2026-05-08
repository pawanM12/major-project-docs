# Dorothea Drug Activity Classification — Modified THDOA-CAMGWO

## Summary

We adapted the THDOA-CAMGWO wrapper feature-selection algorithm to the Dorothea NIPS 2003 dataset (800 train / 350 valid compounds; 100,000 binary structural features split 50K real / 50K probe noise; 1:9 class imbalance). A standard chi2 filter pre-selected 5,000 features (Stage 0); the wrapper then ran on the dense 5,000-dim filtered space using a LightGBM-AUC fitness with class weighting and 3-fold stratified cross validation. We compared the resulting consensus selections against the chi2 filter and an all-features baseline using LightGBM tuned with Optuna and evaluated on the held-out validation set. **Verdict:** No wrapper consensus configuration exceeded the chi2 filter on validation AUC. Best validation AUC: 0.8872 (CHI2_5000) vs. 0.8046 (CONSENSUS_K1, 13 features) and 0.7383 (CONSENSUS_K2, 3 features). The wrapper-loses-to-filter outcome held across all three seeds run (42, 123, 456); per the project's autonomous decision rules, the multi-seed phase was reduced from 5 seeds to 3 because the pilot's validation AUC was 0.093 below the chi2 baseline.

## Dataset

Dorothea is a drug-discovery binary classification task from the NIPS 2003 Feature Selection Challenge: predict whether a small molecule binds thrombin from sparse 0/1 structural descriptors. The training set contains 800 compounds (78 active, 722 inactive); the validation set contains 350 compounds (34 active). The official test labels were never released, so the validation set is the only held-out evaluation available. The 100,000 features comprise 50,000 real chemical descriptors and 50,000 random probe distractors injected to test feature-selection robustness. Density is ~0.91% nonzero entries.

## Modifications made to the original THDOA-CAMGWO

- **Stage 0 (chi2 filter pre-selection, 100K -> 5,000)**. This is an established approach for high-dimensional wrapper feature selection on Dorothea; we cite Li, Fong, Siu (TSS-FS, 2016) and Mohamadi et al. (IWSSr-SFLA, 2019) as precedent. We do not claim novelty for the filter step.
- **Fitness classifier: KNN(k=5) -> LightGBM(class_weight='balanced')**. K-nearest-neighbour distances become uninformative in sparse 100K-dim binary space; LightGBM handles sparse high-dim data and the 1:9 class imbalance via reweighting.
- **Fitness metric: accuracy -> AUC**. With 9.75% positives, accuracy is trivially driven by the majority class; AUC is the standard metric for this dataset.
- **CV: KFold(5) -> StratifiedKFold(3)**. Stratification ensures positives in every fold; reducing to 3 folds keeps runtime tractable.
- **Iteration counts: 50 -> 20** for both THDOA and CAMGWO stages. Reason: runtime budget on sparse high-dim data.
- **Multi-seed protocol: 3 seeds (42, 123, 456)**. The pilot underperformed the chi2 baseline by 0.093 AUC, which triggered the project's master autonomous rule "more than 0.01 below the filter -> run 3 seeds total to confirm a robust negative result". Less statistical power than the standard 10-seed protocol used on B3DB and Ames.

## Pilot run (seed = 42)

- Wall clock: 4.4 min
- THDOA: 114s, CAMGWO: 72s, Pruning: 57s
- Features after THDOA: 1713; after CAMGWO: 1065; after pruning: 5
- Best fitness — THDOA: 0.1446, CAMGWO: 0.1310; final pruning CV-AUC: 0.8470

The pruning behavior is worth flagging: the greedy backward elimination with `tol = 0.001` on AUC removed 1,060 of the 1,065 post-CAMGWO features in a single pass while CV-AUC barely moved (0.8460 -> 0.8470). The same pattern repeated across seeds — every seed's pruning phase pruned to 5–6 features. With 800 training compounds and 78 positives, 3-fold CV-AUC is noisy enough that AUC differences below 0.001 are well within sampling noise, so the AUC-tolerance pruning effectively removes any feature whose removal does not collapse the CV-AUC below the surviving "lucky" subset. This is a CV-overfitting failure mode, not a property of the metaheuristic.

## Phase-5 pilot validation

| label | n_features | auc | balanced_acc | f1 | mcc | tp | fp | tn | fn | best_cv_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PILOT_OURS | 5 | 0.7936 | 0.7883 | 0.6176 | 0.5765 | 21 | 13 | 303 | 13 | 0.8490 |
| CHI2_5000 | 5000 | 0.8871 | 0.7830 | 0.6557 | 0.6283 | 20 | 7 | 309 | 14 | 0.9416 |
| NO_SELECTION | 100000 | 0.8214 | 0.7405 | 0.5965 | 0.5749 | 17 | 6 | 310 | 17 | 0.8527 |

Decision: **pilot_auc 0.7936 is 0.0934 below chi2_auc 0.8871 (delta -0.0934). Master autonomous rule (>0.01 below): run 2 additional seeds for 3-seed total to confirm wrapper-loses-to-filter result.**

## Multi-seed selections

Completed seeds: [42, 123, 456]
- seed 42: 5 features, final CV-AUC 0.8470, wall 4.4 min
- seed 123: 5 features, final CV-AUC 0.8311, wall 2.5 min
- seed 456: 6 features, final CV-AUC 0.8523, wall 3.0 min

## Stability

- Selection sizes: seed 42 = 5, seed 123 = 5, seed 456 = 6 (mean 5.33, std 0.47)
- Unique features in union (k=1): 13
- Selected in >=2 seeds (k=2): 3 — features `5678`, `25761`, `75363` (2 real, 1 probe)
- Selected in all 3 seeds (k=3): 0
- Mean pairwise Jaccard: 0.1111 (one feature shared per pair, on average)
- Random baseline Jaccard for selections of this size out of 5,000 candidates: 0.000534
- Stability ratio: 208.2 (substantially above random)

The k=2 features all rank among the top of the chi2 filter scores (5678 chi2=135.6, 25761 chi2=271.6, 75363 chi2=245.4). In other words, the wrapper's most stable selections are exactly the features the filter would have pulled out anyway.

## Final comparison on validation set

| label | n_features | auc | balanced_acc | accuracy | f1 | mcc | tp | fp | tn | fn | best_cv_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CHI2_5000 | 5000 | 0.8872 | 0.7846 | 0.9429 | 0.6667 | 0.6429 | 20 | 6 | 310 | 14 | 0.9497 |
| CONSENSUS_K1 | 13 | 0.8046 | 0.7883 | 0.9257 | 0.6176 | 0.5765 | 21 | 13 | 303 | 13 | 0.8836 |
| CONSENSUS_K2 | 3 | 0.7383 | 0.7342 | 0.9229 | 0.5574 | 0.5198 | 17 | 10 | 306 | 17 | 0.8156 |
| NO_SELECTION | 100000 | 0.8295 | 0.7405 | 0.9343 | 0.5965 | 0.5749 | 17 | 6 | 310 | 17 | 0.8618 |

## Limitations

- The NIPS 2003 test labels were never released; the validation set is therefore the only held-out evaluation. We do **not** compare these numbers to the original challenge submissions.
- Only 3 seeds (42, 123, 456) were run, instead of 5 (the configurable target) or the 10-seed protocol used on B3DB and Ames. The reduction was the project's autonomous response to the pilot's wrapper-loses-to-filter result; see "Modifications" above. Statistical power is reduced accordingly.
- The fitness function (LightGBM/AUC/StratifiedKFold(3)) differs from the original (KNN/accuracy/KFold(5)). This makes the Dorothea variant a different operating point of the algorithm, not the same one tested elsewhere; we label it THDOA-CAMGWO-D.
- The chi2 pre-filter is borrowed methodology, not a contribution of this work.

## Conclusion

On Dorothea, the modified THDOA-CAMGWO wrapper (with chi2 pre-filter, LightGBM/AUC fitness, AUC-tolerance greedy pruning) **does not improve** on the chi2 filter alone. The CHI2_5000 baseline reaches validation AUC 0.8872; the best wrapper consensus (CONSENSUS_K1, 13 features) reaches 0.8046, an absolute drop of 0.083. This holds across all three seeds tested. Two failure modes contribute:

1. **AUC-tolerance pruning is too aggressive on small training sets.** With 800 samples and 78 positives, 3-fold CV-AUC sampling noise is comparable to the `tol = 0.001` cutoff, so the greedy step strips features down to 3-6 even when retaining many of them would have been safer. The pruning's reported CV-AUC (~0.85) is itself an overfit estimate — validation AUC is 0.05–0.10 lower for these tiny selections.

2. **A tuned LightGBM uses a 5,000-feature filter as effective embedded selection.** The chi2 filter's top features carry the signal; LightGBM's split-finding implicitly down-weights uninformative features at training time. The wrapper is asked to compete with that implicit selection while operating on too few features.

This dataset tests the algorithm in a regime — very wide (100K columns), very sparse (~0.91% nonzero), severe imbalance (1:9), and small absolute training set (800 samples) — that is qualitatively different from the B3DB/Ames experiments the original THDOA-CAMGWO was tuned on. The wrapper's stability across seeds is real (Jaccard 208× over random), and the k=2 consensus features it converges on do match the top of the chi2 ranking, but the pruning stage strips selections below the size at which a tree-based classifier can compete with a more permissive filter. Future work for this dataset should either widen the pruning tolerance, switch to a feature-count-bounded pruning rule, or skip the pruning stage entirely and use the unpruned post-CAMGWO mask.
