"""
MAO SVM Baselines — 10 runs each
Methods: No Selection | MI Filter (20%) | Standalone GWO | Standalone PSO
Uses: mao_padel_preprocessed_fixed.csv
Saves: mao_baselines_svm.json

Run:  caffeinate -i python run_mao_baselines_svm.py
Script auto-resumes if interrupted.
"""

import json, os, time
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif

# ─────────────────────────────────────────────
DATA_FILE   = "mao_padel_preprocessed_fixed.csv"
OUTPUT_FILE = "mao_baselines_svm.json"
N_RUNS      = 10
BASE_SEED   = 2000
CV_FOLDS    = 5
CV_SEED     = 42
ALPHA       = 0.99
BETA        = 0.01
# ─────────────────────────────────────────────

print("=" * 60)
print("MAO SVM Baselines")
print("=" * 60)

df = pd.read_csv(DATA_FILE)
feature_cols = [c for c in df.columns if c not in ['Name', 'label']]
X = df[feature_cols].values.astype(np.float64)
y = df['label'].values.astype(int)
d = X.shape[1]

print(f"Compounds: {X.shape[0]} | Features: {d} | Runs: {N_RUNS}")
print("=" * 60)


def evaluate(mask, X, y):
    selected = np.where(mask == 1)[0]
    if len(selected) == 0:
        return 0.0, 0.0
    X_sel = X[:, selected]
    svm   = SVC(kernel='rbf', C=1.0, gamma='scale',
                probability=True, random_state=CV_SEED)
    skf   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    acc   = cross_val_score(svm, X_sel, y, cv=skf,
                            scoring='accuracy', n_jobs=-1).mean()
    auc_scores = []
    for tr, te in skf.split(X_sel, y):
        svm.fit(X_sel[tr], y[tr])
        proba = svm.predict_proba(X_sel[te])[:, 1]
        auc_scores.append(roc_auc_score(y[te], proba))
    return float(acc), float(np.mean(auc_scores))


def fitness_fn(mask, X, y):
    selected = np.where(mask == 1)[0]
    if len(selected) == 0:
        return 1.0
    X_sel = X[:, selected]
    svm   = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=CV_SEED)
    skf   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    acc   = cross_val_score(svm, X_sel, y, cv=skf,
                            scoring='accuracy', n_jobs=-1).mean()
    return ALPHA * (1.0 - acc) + BETA * (len(selected) / d)


def run_no_selection(X, y, seed):
    mask = np.ones(d, dtype=int)
    acc, auc = evaluate(mask, X, y)
    return {"accuracy": acc, "auc": auc, "n_features": d}


def run_mi_filter(X, y, seed):
    mi     = mutual_info_classif(X, y, random_state=seed)
    n_keep = max(1, int(0.2 * d))
    top    = np.argsort(mi)[::-1][:n_keep]
    mask   = np.zeros(d, dtype=int)
    mask[top] = 1
    acc, auc = evaluate(mask, X, y)
    return {"accuracy": acc, "auc": auc, "n_features": int(mask.sum())}


def run_standalone_gwo(X, y, seed):
    rng      = np.random.default_rng(seed)
    n_wolves = 30
    T        = 100
    thresh   = 0.5
    t0       = time.time()

    positions = rng.random((n_wolves, d))
    fits = np.array([fitness_fn(positions[i] >= thresh, X, y)
                     for i in range(n_wolves)])

    si = np.argsort(fits)
    alpha_pos, alpha_fit = positions[si[0]].copy(), fits[si[0]]
    beta_pos,  beta_fit  = positions[si[1]].copy(), fits[si[1]]
    delta_pos, delta_fit = positions[si[2]].copy(), fits[si[2]]

    for t in range(T):
        a = 2.0 - 2.0 * t / T
        for i in range(n_wolves):
            r1, r2 = rng.random(d), rng.random(d)
            X1 = alpha_pos - (2*a*r1 - a) * abs(2*r2*alpha_pos - positions[i])
            r1, r2 = rng.random(d), rng.random(d)
            X2 = beta_pos  - (2*a*r1 - a) * abs(2*r2*beta_pos  - positions[i])
            r1, r2 = rng.random(d), rng.random(d)
            X3 = delta_pos - (2*a*r1 - a) * abs(2*r2*delta_pos - positions[i])
            positions[i] = np.clip((X1+X2+X3)/3, 0, 1)
            fits[i] = fitness_fn(positions[i] >= thresh, X, y)

        si = np.argsort(fits)
        if fits[si[0]] < alpha_fit:
            alpha_pos, alpha_fit = positions[si[0]].copy(), fits[si[0]]
        if fits[si[1]] < beta_fit:
            beta_pos,  beta_fit  = positions[si[1]].copy(), fits[si[1]]
        if fits[si[2]] < delta_fit:
            delta_pos, delta_fit = positions[si[2]].copy(), fits[si[2]]

    best_mask = (alpha_pos >= thresh).astype(int)
    acc, auc  = evaluate(best_mask, X, y)
    return {"accuracy": acc, "auc": auc,
            "n_features": int(best_mask.sum()),
            "runtime_s": round(time.time() - t0, 2)}


def run_standalone_pso(X, y, seed):
    rng         = np.random.default_rng(seed)
    n_particles = 30
    T           = 100
    w           = 0.729
    c1, c2      = 1.494, 1.494
    thresh      = 0.5
    t0          = time.time()

    pos  = rng.random((n_particles, d))
    vel  = rng.uniform(-1, 1, (n_particles, d))
    fits = np.array([fitness_fn(pos[i] >= thresh, X, y)
                     for i in range(n_particles)])

    pbest_pos = pos.copy()
    pbest_fit = fits.copy()
    gbest_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]

    for t in range(T):
        r1, r2 = rng.random((n_particles, d)), rng.random((n_particles, d))
        vel = (w * vel
               + c1 * r1 * (pbest_pos - pos)
               + c2 * r2 * (gbest_pos - pos))
        pos = np.clip(pos + vel, 0, 1)
        fits = np.array([fitness_fn(pos[i] >= thresh, X, y)
                         for i in range(n_particles)])
        improved = fits < pbest_fit
        pbest_pos[improved] = pos[improved]
        pbest_fit[improved] = fits[improved]
        best_i = np.argmin(pbest_fit)
        if pbest_fit[best_i] < gbest_fit:
            gbest_pos = pbest_pos[best_i].copy()
            gbest_fit = pbest_fit[best_i]

    best_mask = (gbest_pos >= thresh).astype(int)
    acc, auc  = evaluate(best_mask, X, y)
    return {"accuracy": acc, "auc": auc,
            "n_features": int(best_mask.sum()),
            "runtime_s": round(time.time() - t0, 2)}


# ─────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────
methods = {
    "No Selection":    run_no_selection,
    "MI Filter (20%)": run_mi_filter,
    "Standalone GWO":  run_standalone_gwo,
    "Standalone PSO":  run_standalone_pso,
}

if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, 'r') as f:
        output = json.load(f)
    print(f"Resuming from {OUTPUT_FILE}")
else:
    output = {"dataset": "MAO", "descriptor": "PaDEL",
              "classifier": "SVM-RBF", "results": {}}

for method_name, method_fn in methods.items():
    if method_name not in output["results"]:
        output["results"][method_name] = []

    completed = len(output["results"][method_name])
    if completed >= N_RUNS:
        print(f"\n{method_name}: already done ({completed} runs) — skipping")
        continue

    print(f"\n{'─'*60}\nMETHOD: {method_name}\n{'─'*60}")

    for run in range(completed, N_RUNS):
        seed = BASE_SEED + run
        print(f"  Run {run+1}/{N_RUNS} (seed={seed}) ...", end=" ", flush=True)
        t0  = time.time()
        res = method_fn(X, y, seed)
        res["run"]       = run + 1
        res["runtime_s"] = res.get("runtime_s", round(time.time()-t0, 2))
        output["results"][method_name].append(res)
        print(f"acc={res['accuracy']:.4f}  feat={res['n_features']}  "
              f"auc={res.get('auc',0):.4f}  {res['runtime_s']:.0f}s")

        with open(OUTPUT_FILE, 'w') as f:
            json.dump(output, f, indent=2)

# ── Summary table ──
print(f"\n{'='*60}")
print(f"{'Method':<22} {'Acc':>8} {'±':>6} {'AUC':>8} {'Feat':>6}")
print(f"{'='*60}")
for method_name in methods:
    runs = output["results"].get(method_name, [])
    if not runs:
        continue
    accs  = [r["accuracy"]    for r in runs]
    aucs  = [r.get("auc", 0) for r in runs]
    feats = [r["n_features"]  for r in runs]
    print(f"{method_name:<22} {np.mean(accs):>8.4f} {np.std(accs):>6.4f} "
          f"{np.mean(aucs):>8.4f} {np.mean(feats):>6.1f}")
print(f"{'='*60}")
print(f"\nSaved → {OUTPUT_FILE}")