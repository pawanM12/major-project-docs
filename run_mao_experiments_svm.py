"""
MAO SVM Full Experiment — 20 runs
Uses: mao_padel_preprocessed_fixed.csv
Saves: mao_results_svm.json

Run:  caffeinate -i python run_mao_experiments_svm.py

Set N_RUNS = 3 for pilot first, then change to 20 for full run.
Script auto-resumes if interrupted.
"""

import json, os, time
import numpy as np
import pandas as pd
from thdoa_amgwo_svm import run_thdoa_amgwo

# ─────────────────────────────────────────────
DATA_FILE   = "mao_padel_preprocessed_fixed.csv"
OUTPUT_FILE = "mao_results_svm.json"
N_RUNS      = 3      # ← change to 20 after pilot passes
BASE_SEED   = 1000
# ─────────────────────────────────────────────

print("=" * 60)
print("THDOA-AMGWO SVM — MAO Experiment")
print("=" * 60)

df = pd.read_csv(DATA_FILE)
feature_cols = [c for c in df.columns if c not in ['Name', 'label']]
X = df[feature_cols].values.astype(np.float64)
y = df['label'].values.astype(int)

print(f"Features : {X.shape[1]}")
print(f"Compounds: {X.shape[0]}")
print(f"Labels   : {np.bincount(y)}  (0=inactive, 1=active)")
print(f"Runs     : {N_RUNS}")
print("=" * 60)

# Resume support
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, 'r') as f:
        output = json.load(f)
    completed = len(output.get("results", []))
    print(f"Resuming: {completed} runs already done.")
else:
    output = {
        "dataset":     "MAO (MAO-A + MAO-B inhibitors)",
        "descriptor":  "PaDEL",
        "classifier":  "SVM-RBF",
        "alpha":       0.99,
        "beta":        0.01,
        "n_compounds": int(X.shape[0]),
        "n_features":  int(X.shape[1]),
        "results":     []
    }
    completed = 0

experiment_start = time.time()

for run in range(completed, N_RUNS):
    seed = BASE_SEED + run
    print(f"\n{'─'*60}")
    print(f"RUN {run+1}/{N_RUNS}  (seed={seed})")
    print(f"{'─'*60}")

    result = run_thdoa_amgwo(X, y, seed=seed)
    result["run"] = run + 1
    output["results"].append(result)

    with open(OUTPUT_FILE, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"  Saved → {OUTPUT_FILE}")

# ── Summary ──
results = output["results"]
accs  = [r["accuracy"]   for r in results]
aucs  = [r["auc"]        for r in results]
feats = [r["n_features"] for r in results]
times = [r["runtime_s"]  for r in results]

print(f"\n{'='*60}")
print(f"SUMMARY — {len(results)} runs")
print(f"{'='*60}")
print(f"Accuracy : {np.mean(accs):.4f} ± {np.std(accs):.4f}")
print(f"AUC      : {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
print(f"Features : {np.mean(feats):.1f} ± {np.std(feats):.1f}")
print(f"Runtime  : {np.mean(times):.1f}s avg  ({np.sum(times)/60:.1f} min total)")

best_idx = int(np.argmax(aucs))
best = results[best_idx]
print(f"\nBest run #{best['run']}:")
print(f"  Accuracy = {best['accuracy']:.4f}")
print(f"  AUC      = {best['auc']:.4f}")
print(f"  Features = {best['n_features']}")

from collections import Counter
freq = Counter()
for r in results:
    freq.update(r["selected_idx"])
print(f"\nTop 10 most-selected descriptors:")
for idx, count in freq.most_common(10):
    print(f"  [{idx}] {feature_cols[idx]:20s}  {count}/{len(results)} runs")

output["summary"] = {
    "n_runs":         len(results),
    "mean_accuracy":  round(float(np.mean(accs)), 4),
    "std_accuracy":   round(float(np.std(accs)), 4),
    "mean_auc":       round(float(np.mean(aucs)), 4),
    "std_auc":        round(float(np.std(aucs)), 4),
    "mean_features":  round(float(np.mean(feats)), 1),
    "std_features":   round(float(np.std(feats)), 1),
    "mean_runtime_s": round(float(np.mean(times)), 1),
    "top_descriptors": [
        {"index": idx, "name": feature_cols[idx], "count": count}
        for idx, count in freq.most_common(10)
    ]
}
with open(OUTPUT_FILE, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\nTotal time: {(time.time()-experiment_start)/60:.1f} min")
print(f"Saved → {OUTPUT_FILE}")