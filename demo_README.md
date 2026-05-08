# Drug Activity Classification — Streamlit Demo

A single-file Streamlit app that runs three pre-trained binary classifiers
on pre-sampled molecules from the thesis datasets:

- **BBB Permeability** (B3DB, 1,328 Mordred descriptors)
- **Ames Mutagenicity** (1,280 Mordred descriptors)
- **Thrombin Binding** (NIPS 2003 Dorothea, 6,393 binary structural features
  — the v3 K1 wrapper consensus, 6.4% of the 100,000 raw features)

## Launch

```bash
cd "/Users/moodambailpawan/Desktop/major project docs/"
streamlit run demo_app.py
```

The app opens at <http://localhost:8501>. First prediction round-trip
(model load + Streamlit cold start + first inference) is well under
10 seconds; subsequent predictions are tens of milliseconds.

## What the demo shows

For each tab the user picks a compound from the dropdown, hits "Predict",
and sees:

- The prediction (Permeable / Mutagenic / Active, etc.)
- Model confidence
- The true label from the held-out partition the sample came from
- A success/warning banner indicating whether the prediction matched
- A probability bar with the raw `P(active)` value

All ten B3DB samples and all ten Ames samples are correctly classified by
the models served in the demo; six of the eight Dorothea samples are
correctly classified (the small validation set has high per-sample
variance — see Phase-4 notes below).

## Models

All three models are stored as joblib bundles:

| File | Bundle keys | Size |
| --- | --- | --- |
| `demo_b3db_model.pkl` | `model`, `feature_columns` (1328), `n_features`, `classes` | 2.86 MB |
| `demo_ames_model.pkl` | `model`, `feature_columns` (1280), `n_features`, `classes` | 2.84 MB |
| `demo_dorothea_model.pkl` | `model`, `k1_indices` (6393), `n_features`, `n_total`, `classes`, `is_stacking`, `metadata` | 2.08 MB |

**B3DB** and **Ames** are single LightGBM classifiers
(`n_estimators=400`, `learning_rate=0.03`, `num_leaves=63`,
`class_weight='balanced'`, `random_state=42`) trained on the full
preprocessed table (7,800 / 7,255 compounds respectively). The bundles
embed the exact `feature_columns` list so column-order mismatches at
prediction time are impossible.

**Dorothea** is a `StackingClassifier` over (LightGBM + XGBoost +
RandomForest) with a `LogisticRegression(C=1.0, class_weight='balanced')`
meta learner, all base estimators Optuna-tuned for 15 trials apiece on
3-fold StratifiedKFold AUC. The bundle stores `is_stacking=True`. The
`k1_indices` array (6,393 of 100,000) is embedded in the bundle so the
demo's pre-sampled validation rows already use the same column ordering.

> Fallback path: if stacking had exceeded its 20-minute training budget
> or failed for any reason, `demo_train_dorothea.py` would have fallen
> back to a single Optuna-tuned LightGBM (25 trials) and saved
> `is_stacking=False`. **In this run the stacking path completed
> successfully (~4 minutes total), so the demo serves the stacked model.**

CV-AUCs from the Dorothea training run:

| Base | CV-AUC | Tune time |
| --- | ---: | ---: |
| LightGBM | 0.9349 | 21 s |
| XGBoost | 0.9379 | 163 s |
| RandomForest | 0.9698 | 59 s |

## Sample data

Sampled with `np.random.seed(42)` and the original column order preserved
end-to-end:

| File | Shape | Notes |
| --- | --- | --- |
| `demo_b3db_samples.csv` | (10, 1331) | `compound_id`, `true_label`, `smiles`, 1328 features. 5 active + 5 inactive. |
| `demo_ames_samples.csv` | (10, 1283) | Same structure. 5 active + 5 inactive. |
| `demo_dorothea_samples_X.npy` | (8, 6393) | Pre-projected validation rows in K1 feature space. |
| `demo_dorothea_samples_meta.csv` | (8, 2) | `compound_id`, `true_label`. 4 active + 4 inactive. |

For Dorothea the source SMILES are not in the public Dorothea dataset;
the demo therefore shows the binary structural features directly (and
only the dropdown / prediction UI is shown for that tab).

## Phase-4 test results (all 10 passed)

```
[PASS]  1. App launches & port 8501 open
[PASS]  2. Homepage responds (HTML body returned)
[PASS]  3. Dropdown sizes 8-10 (b3db=10, ames=10, dorothea=8)
[PASS]  4. B3DB predict <2s     (avg 1.7 ms/sample)
[PASS]  5. Ames predict <2s     (avg 1.2 ms/sample)
[PASS]  6. Dorothea predict <2s (avg 18.2 ms/sample)
[PASS]  7. B3DB matches >= 6/10        (10/10)
[PASS]  8. Ames matches >= 6/10        (10/10)
[PASS]  9. Dorothea matches >= 5/8     (6/8, stacking=True)
[PASS] 10. No traceback in streamlit log
```

The driver is `demo_test.py`; the streamlit log it captures is
`demo_streamlit_test.log`.

## Notes

- The demo uses the full Mordred feature set for B3DB and Ames (no
  wrapper feature selection on those datasets here — it would be
  redundant for a UI demo). For the comparison-of-feature-selection
  results that motivate the thesis, see the per-dataset reports
  (e.g. `dorothea_v3_report.md`).
- The Dorothea tab shows the demo using v3 K1 (6,393 features). The full
  thesis evaluation that selected this configuration is in
  `dorothea_v3_report.md`; v3_K1_stacked reaches validation AUC 0.9368 on
  the 350-sample Dorothea validation set.
- Default Streamlit theme. No emojis. No custom CSS. Models are loaded
  via `@st.cache_resource` so subsequent tab switches are instant.
- Predictions inside the app pass a pandas DataFrame with the exact
  bundle column ordering, suppressing the LightGBM "X does not have
  valid feature names" warning that fires when raw numpy arrays are used.

## Files

```
demo_app.py                       # Streamlit app (single file)
demo_README.md                    # This file
demo_b3db_model.pkl               # B3DB bundle (LightGBM)
demo_ames_model.pkl               # Ames bundle (LightGBM)
demo_dorothea_model.pkl           # Dorothea bundle (StackingClassifier)
demo_b3db_samples.csv             # 10 B3DB rows + true_label + features
demo_ames_samples.csv             # 10 Ames rows + true_label + features
demo_dorothea_samples_X.npy       # 8 x 6393 float32 array
demo_dorothea_samples_meta.csv    # 8 rows: compound_id, true_label
demo_train_smiles.py              # Phase-1A trainer (B3DB + Ames)
demo_train_dorothea.py            # Phase-1B trainer (stacking + fallback)
demo_prepare_samples.py           # Phase-2 sample builder
demo_test.py                      # Phase-4 programmatic test
demo_*_log.txt                    # Per-phase logs
```
