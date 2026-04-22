"""
THDOA-AMGWO: Hybrid Metaheuristic Feature Selection
SVM Version — alpha=0.99, beta=0.01
Fitness classifier: SVM-RBF with 5-fold stratified CV

Stages:
  1. THDOA  — Thermodynamic Heat Diffusion (exploration)
  2. AMGWO  — Adaptive Modified Grey Wolf Optimizer (exploitation)
  3. Greedy Pruning — Backward elimination

Team: Moodambail Pawan | Jaiveer Singh | Joel Ajith Thomas | Kartik Vinay Hegde
Guide: Pradeep Kumar D | MSRIT CSE | IEEE Access
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
import time

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
ALPHA = 0.99
BETA  = 0.01

THDOA_N_AGENTS = 20
THDOA_MAX_ITER = 50
THDOA_R        = 0.1
THDOA_C        = 0.99
THDOA_K        = 10
THDOA_THRESH   = 0.5

GWO_N_WOLVES  = 30
GWO_MAX_ITER  = 50
GWO_THRESH    = 0.5

PRUNE_TOL     = 0.001

CV_FOLDS      = 5
CV_SEED       = 42


# ─────────────────────────────────────────────
# FITNESS FUNCTION (SVM-RBF)
# ─────────────────────────────────────────────
def fitness(mask, X, y):
    selected = np.where(mask == 1)[0]
    d = X.shape[1]
    if len(selected) == 0:
        return 1.0
    X_sel = X[:, selected]
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=CV_SEED)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    scores = cross_val_score(svm, X_sel, y, cv=skf, scoring='accuracy', n_jobs=-1)
    acc = scores.mean()
    return ALPHA * (1.0 - acc) + BETA * (len(selected) / d)


def accuracy_cv(mask, X, y):
    selected = np.where(mask == 1)[0]
    if len(selected) == 0:
        return 0.0
    X_sel = X[:, selected]
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=CV_SEED)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    return cross_val_score(svm, X_sel, y, cv=skf, scoring='accuracy', n_jobs=-1).mean()


# ─────────────────────────────────────────────
# STAGE 1 — THDOA
# ─────────────────────────────────────────────
def thdoa(X, y, rng):
    n, d = X.shape
    n_agents = THDOA_N_AGENTS

    from sklearn.feature_selection import mutual_info_classif
    mi_scores = mutual_info_classif(X, y, random_state=CV_SEED)
    rank = np.argsort(mi_scores)[::-1]
    M = max(1, int(0.1 * d))

    positions = np.zeros((n_agents, d))
    for i in range(n_agents):
        for f in rank[:M]:
            positions[i, f] = rng.uniform(0.6, 1.0)
        L_i = round(d / n_agents * (i + 1))
        for f in rank[M:L_i]:
            positions[i, f] = rng.uniform(0.0, 0.6)
    positions = np.clip(positions, 0.0, 1.0)

    fits = np.array([fitness(positions[i] >= THDOA_THRESH, X, y)
                     for i in range(n_agents)])

    best_idx  = np.argmin(fits)
    best_pos  = positions[best_idx].copy()
    best_fit  = fits[best_idx]
    history   = [best_fit]

    activation_sum = np.zeros(d)
    active_mask    = np.ones(d, dtype=bool)

    for t in range(THDOA_MAX_ITER):
        for i in range(n_agents):
            neighbours_idx = rng.choice(
                [j for j in range(n_agents) if j != i], size=3, replace=False)
            mean_nb = positions[neighbours_idx].mean(axis=0)
            positions[i] = positions[i] + THDOA_R * (mean_nb - positions[i])
            positions[i] = THDOA_C * positions[i]
            positions[i][~active_mask] = 0.0
            positions[i] = np.clip(positions[i], 0.0, 1.0)

            mask = (positions[i] >= THDOA_THRESH).astype(int)
            f    = fitness(mask, X, y)
            if f < fits[i]:
                fits[i] = f
            if f < best_fit:
                best_fit = f
                best_pos = positions[i].copy()

        activation_sum += (positions >= THDOA_THRESH).sum(axis=0)
        if (t + 1) % THDOA_K == 0:
            freq = activation_sum / (n_agents * (t + 1))
            active_mask = freq > 0.05
            activation_sum = np.zeros(d)

        history.append(best_fit)

    best_mask = (best_pos >= THDOA_THRESH).astype(int)
    return best_mask, best_fit, history


# ─────────────────────────────────────────────
# STAGE 2 — AMGWO
# ─────────────────────────────────────────────
def amgwo(X, y, warm_start_mask, rng):
    n, d = X.shape
    n_wolves = GWO_N_WOLVES
    T = GWO_MAX_ITER

    positions = np.zeros((n_wolves, d))
    positions[0] = warm_start_mask.astype(float)
    for i in range(1, n_wolves):
        noise = rng.uniform(-0.3, 0.3, size=d)
        positions[i] = np.clip(warm_start_mask.astype(float) + noise, 0.0, 1.0)

    fits = np.array([fitness(positions[i] >= GWO_THRESH, X, y)
                     for i in range(n_wolves)])

    sorted_idx = np.argsort(fits)
    alpha_pos, alpha_fit = positions[sorted_idx[0]].copy(), fits[sorted_idx[0]]
    beta_pos,  beta_fit  = positions[sorted_idx[1]].copy(), fits[sorted_idx[1]]
    delta_pos, delta_fit = positions[sorted_idx[2]].copy(), fits[sorted_idx[2]]

    history = [alpha_fit]

    for t in range(T):
        a = 2.0 * (1.0 - (t ** 2) / (T ** 2))

        for i in range(n_wolves):
            r1, r2 = rng.random(d), rng.random(d)
            A1 = 2 * a * r1 - a; C1 = 2 * r2
            X1 = alpha_pos - A1 * abs(C1 * alpha_pos - positions[i])

            r1, r2 = rng.random(d), rng.random(d)
            A2 = 2 * a * r1 - a; C2 = 2 * r2
            X2 = beta_pos - A2 * abs(C2 * beta_pos - positions[i])

            r1, r2 = rng.random(d), rng.random(d)
            A3 = 2 * a * r1 - a; C3 = 2 * r2
            X3 = delta_pos - A3 * abs(C3 * delta_pos - positions[i])

            positions[i] = np.clip((X1 + X2 + X3) / 3.0, 0.0, 1.0)

            current_mask = (positions[i] >= GWO_THRESH).astype(int)
            density = current_mask.sum() / d
            p_mut = 0.1 + 0.4 * density
            mut_mask = rng.random(d) < p_mut
            positions[i][mut_mask] = 1.0 - positions[i][mut_mask]
            positions[i] = np.clip(positions[i], 0.0, 1.0)

            f = fitness((positions[i] >= GWO_THRESH).astype(int), X, y)
            fits[i] = f

        sorted_idx = np.argsort(fits)
        if fits[sorted_idx[0]] < alpha_fit:
            alpha_pos, alpha_fit = positions[sorted_idx[0]].copy(), fits[sorted_idx[0]]
        if fits[sorted_idx[1]] < beta_fit:
            beta_pos,  beta_fit  = positions[sorted_idx[1]].copy(), fits[sorted_idx[1]]
        if fits[sorted_idx[2]] < delta_fit:
            delta_pos, delta_fit = positions[sorted_idx[2]].copy(), fits[sorted_idx[2]]

        history.append(alpha_fit)

    best_mask = (alpha_pos >= GWO_THRESH).astype(int)
    return best_mask, alpha_fit, history


# ─────────────────────────────────────────────
# STAGE 3 — GREEDY PRUNING
# ─────────────────────────────────────────────
def greedy_pruning(mask, X, y):
    current_mask = mask.copy()
    base_acc = accuracy_cv(current_mask, X, y)

    changed = True
    passes  = 0
    while changed and passes < 2:
        changed = False
        passes += 1
        for f in np.where(current_mask == 1)[0]:
            trial = current_mask.copy()
            trial[f] = 0
            if trial.sum() == 0:
                continue
            trial_acc = accuracy_cv(trial, X, y)
            if (base_acc - trial_acc) < PRUNE_TOL:
                current_mask = trial
                base_acc     = trial_acc
                changed      = True

    return current_mask, base_acc


# ─────────────────────────────────────────────
# FULL PIPELINE — ONE RUN
# ─────────────────────────────────────────────
def run_thdoa_amgwo(X, y, seed=None):
    rng = np.random.default_rng(seed)
    t0  = time.time()

    print(f"  [Stage 1] THDOA  (n_agents={THDOA_N_AGENTS}, iters={THDOA_MAX_ITER})")
    s1_mask, s1_fit, s1_history = thdoa(X, y, rng)
    t1 = time.time()
    print(f"    → fitness={s1_fit:.4f}, features={s1_mask.sum()}, time={t1-t0:.1f}s")

    print(f"  [Stage 2] AMGWO  (n_wolves={GWO_N_WOLVES}, iters={GWO_MAX_ITER})")
    s2_mask, s2_fit, s2_history = amgwo(X, y, s1_mask, rng)
    t2 = time.time()
    print(f"    → fitness={s2_fit:.4f}, features={s2_mask.sum()}, time={t2-t1:.1f}s")

    print(f"  [Stage 3] Greedy Pruning  (tol={PRUNE_TOL})")
    s3_mask, s3_acc = greedy_pruning(s2_mask, X, y)
    t3 = time.time()
    print(f"    → accuracy={s3_acc:.4f}, features={s3_mask.sum()}, time={t3-t2:.1f}s")

    selected = np.where(s3_mask == 1)[0]
    svm_final = SVC(kernel='rbf', C=1.0, gamma='scale',
                    probability=True, random_state=CV_SEED)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)

    acc_scores = cross_val_score(svm_final, X[:, selected], y,
                                 cv=skf, scoring='accuracy', n_jobs=-1)
    auc_scores = []
    for tr, te in skf.split(X[:, selected], y):
        svm_final.fit(X[tr][:, selected], y[tr])
        proba = svm_final.predict_proba(X[te][:, selected])[:, 1]
        auc_scores.append(roc_auc_score(y[te], proba))

    total_time = t3 - t0
    print(f"  ✓ Done | acc={acc_scores.mean():.4f} | AUC={np.mean(auc_scores):.4f} "
          f"| features={s3_mask.sum()} | time={total_time:.1f}s")

    return {
        "accuracy":        float(acc_scores.mean()),
        "accuracy_std":    float(acc_scores.std()),
        "auc":             float(np.mean(auc_scores)),
        "n_features":      int(s3_mask.sum()),
        "selected_idx":    selected.tolist(),
        "runtime_s":       round(total_time, 2),
        "stage1_fitness":  float(s1_fit),
        "stage2_fitness":  float(s2_fit),
        "stage3_accuracy": float(s3_acc),
        "s1_history":      s1_history,
        "s2_history":      s2_history,
        "seed":            seed,
    }