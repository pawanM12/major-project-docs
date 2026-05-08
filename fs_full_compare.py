"""
fs_full_compare.py - Compare hybrid metaheuristic + classical FS methods
on B3DB and Ames Mordred descriptor datasets.

Methods (13 total):
  Filters/baselines: No_Selection, Chi2, MI, L1 (Lasso), RandomForest, RFE
  Hybrid metaheuristics: APPSO, EMSWOA, HMOFA, IA-FLFS, MIGWO, PSO-CSM, PSTD-CCEA

Final evaluator: 5-fold StratifiedKFold + LightGBM (matches main pipeline).
Inner fitness for wrappers: 3-fold CV with KNN(k=5), n_jobs=2.

Saves intermediate after each method:
  fs_comparison_partial_b3db.json
  fs_comparison_partial_ames.json
Final consolidated:
  fs_comparison_results.json

Runtime estimate: 4-8 hours total for both datasets on a Mac.
"""

import numpy as np
import pandas as pd
import time
import json
import math
import warnings
import lightgbm as lgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_selection import mutual_info_classif, chi2, SelectKBest, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                              matthews_corrcoef, precision_score, recall_score)
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression

warnings.filterwarnings('ignore')
SEED = 42

# ============================================================
#  Data loading (matches your existing pipeline)
# ============================================================
def load_data(csv_path, label_col='active'):
    df = pd.read_csv(csv_path)
    y = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df) * 0.8))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    return MinMaxScaler().fit_transform(df.values), y

# ============================================================
#  Final evaluator: LightGBM 5-fold (matches main pipeline)
# ============================================================
def evaluate_selection(X, y, selected_idx):
    if len(selected_idx) == 0:
        return None
    X_sel = X[:, selected_idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    aucs, accs, f1s, mccs, precs, recs = [], [], [], [], [], []
    for tr, te in skf.split(X_sel, y):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                num_leaves=31, n_jobs=-1, verbose=-1,
                                random_state=SEED)
        m.fit(X_sel[tr], y[tr])
        p = m.predict_proba(X_sel[te])[:, 1]
        pc = (p > 0.5).astype(int)
        aucs.append(roc_auc_score(y[te], p))
        accs.append(accuracy_score(y[te], pc))
        f1s.append(f1_score(y[te], pc))
        mccs.append(matthews_corrcoef(y[te], pc))
        precs.append(precision_score(y[te], pc, zero_division=0))
        recs.append(recall_score(y[te], pc))
    return {
        'n_features': int(len(selected_idx)),
        'auc_mean': float(np.mean(aucs)), 'auc_std': float(np.std(aucs)),
        'acc_mean': float(np.mean(accs)), 'acc_std': float(np.std(accs)),
        'f1_mean':  float(np.mean(f1s)),  'f1_std':  float(np.std(f1s)),
        'mcc_mean': float(np.mean(mccs)), 'mcc_std': float(np.std(mccs)),
        'prec_mean': float(np.mean(precs)),
        'rec_mean':  float(np.mean(recs)),
    }

# ============================================================
#  Shared inner-fitness for wrappers (KNN k=5, 3-fold CV)
#  n_jobs=2 to avoid CPU thrashing on a Mac
# ============================================================
def inner_fitness(X, y, mask, alpha=0.9):
    if mask.sum() == 0:
        return 1.0
    X_sel = X[:, mask.astype(bool)]
    try:
        scores = cross_val_score(KNeighborsClassifier(n_neighbors=5),
                                 X_sel, y, cv=3, n_jobs=2)
        err = 1 - np.mean(scores)
    except Exception:
        return 1.0
    return alpha * err + (1 - alpha) * (mask.sum() / X.shape[1])

# ============================================================
#  Classical baselines
# ============================================================
def fs_chi2(X, y, k=128):
    s = SelectKBest(chi2, k=k)
    s.fit(X, y)
    return np.where(s.get_support())[0]

def fs_mi(X, y, k=128):
    mi = mutual_info_classif(X, y, random_state=SEED)
    return np.argsort(-mi)[:k]

def fs_l1(X, y, max_features=200):
    clf = LogisticRegression(penalty='l1', solver='liblinear', C=0.05,
                              max_iter=1000, random_state=SEED)
    clf.fit(X, y)
    coef = np.abs(clf.coef_[0])
    nonzero = np.where(coef > 0)[0]
    if len(nonzero) > max_features:
        return np.argsort(-coef)[:max_features]
    if len(nonzero) > 0:
        return nonzero
    return np.argsort(-coef)[:50]

def fs_rf(X, y, k=200):
    rf = RandomForestClassifier(n_estimators=200, max_depth=15,
                                 random_state=SEED, n_jobs=-1)
    rf.fit(X, y)
    return np.argsort(-rf.feature_importances_)[:k]

def fs_rfe(X, y, k=200):
    est = LogisticRegression(max_iter=500, random_state=SEED, n_jobs=-1)
    rfe = RFE(est, n_features_to_select=k, step=0.2)
    rfe.fit(X, y)
    return np.where(rfe.support_)[0]

# ============================================================
#  Hybrid metaheuristics (adapted from your uploaded scripts)
#  All use shared inner_fitness for fair comparison
# ============================================================

# ----- APPSO -----
def cubic_chaotic_map(size, rho=4):
    y = np.random.rand(*size)
    for _ in range(10):
        y = np.clip(y, 1e-5, 0.9999)
        y = rho * y * (1 - y**2)
    return y

def fs_appso(X, y, n_particles=20, n_gen=15):
    np.random.seed(SEED)
    D = X.shape[1]
    weights = mutual_info_classif(X, y, random_state=SEED)
    threshold = np.mean(weights)
    chaos = cubic_chaotic_map((n_particles, D))
    pop = np.zeros((n_particles, D), dtype=int)
    for i in range(n_particles):
        for j in range(D):
            prob = chaos[i, j]
            pop[i, j] = (1 if prob > 0.3 else 0) if weights[j] > threshold else (1 if prob > 0.7 else 0)
    fitness = np.array([inner_fitness(X, y, p) for p in pop])
    gbest = pop[np.argmin(fitness)].copy()
    gbest_fit = np.min(fitness)
    norm_w = (weights - weights.min()) / (weights.max() - weights.min() + 1e-6)
    for gen in range(n_gen):
        sorted_idx = np.argsort(fitness)
        for i in range(n_particles - 1, n_particles // 2, -1):
            loser = sorted_idx[i]
            winner = sorted_idx[i - n_particles // 2]
            if np.random.rand() < 0.6:
                pop[loser] = gbest.copy()
            else:
                freq = np.mean(pop, axis=0)
                P = 0.1 * (-4 * norm_w**2 + 4 * norm_w) + 0.1 * freq
                flip = np.random.rand(D) < P
                new_p = pop[winner].copy()
                new_p[flip] = 1 - new_p[flip]
                pop[loser] = new_p
        fitness = np.array([inner_fitness(X, y, p) for p in pop])
        cur = np.argmin(fitness)
        if fitness[cur] < gbest_fit:
            gbest_fit = fitness[cur]
            gbest = pop[cur].copy()
    return np.where(gbest == 1)[0]

# ----- EMSWOA -----
def sigmoid(x):
    return 1 / (1 + np.exp(-2 * np.clip(x, -50, 50)))

def fs_emswoa(X, y, max_iter=15, pop_size=20):
    np.random.seed(SEED)
    dim = X.shape[1]
    pop = np.random.randint(0, 2, (pop_size, dim))
    fitness = np.array([inner_fitness(X, y, p) for p in pop])
    best_idx = np.argmin(fitness)
    best_pos = pop[best_idx].copy()
    best_fit = fitness[best_idx]
    for t in range(max_iter):
        a = 2 - t * (2 / max_iter)
        for i in range(pop_size):
            r = np.random.rand(dim)
            A = 2 * a * r - a
            C = 2 * np.random.rand(dim)
            if np.random.rand() < 0.5:
                if abs(A[0]) < 1:
                    new_pos = best_pos - A * np.abs(C * best_pos - pop[i])
                else:
                    rand_pos = pop[np.random.randint(pop_size)]
                    new_pos = rand_pos - A * np.abs(C * rand_pos - pop[i])
            else:
                l = np.random.uniform(-1, 1)
                new_pos = np.abs(best_pos - pop[i]) * np.exp(l) * np.cos(2 * np.pi * l) + best_pos
            delta = new_pos - pop[i]
            pop[i] = (np.random.rand(dim) < sigmoid(delta)).astype(int)
            fitness[i] = inner_fitness(X, y, pop[i])
        cur = np.argmin(fitness)
        if fitness[cur] < best_fit:
            best_fit = fitness[cur]
            best_pos = pop[cur].copy()
    return np.where(best_pos == 1)[0]

# ----- HMOFA (simplified) -----
def fs_hmofa(X, y, pop_size=15, max_gen=15):
    np.random.seed(SEED)
    D = X.shape[1]
    chi2_score = chi2(X, y)[0]
    mi = mutual_info_classif(X, y, random_state=SEED)
    scores = MinMaxScaler().fit_transform(np.vstack([chi2_score, mi]).T).mean(axis=1)
    k = max(2, min(20, D // 50))
    kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=5).fit(scores.reshape(-1, 1))
    clusters = [np.where(kmeans.labels_ == i)[0] for i in range(k)]
    pop = []
    for _ in range(pop_size):
        ind = np.zeros(D, dtype=int)
        for c in clusters:
            ind[np.random.choice(c)] = 1
        pop.append(ind)
    pop = np.array(pop)
    for gen in range(max_gen):
        fitness = np.array([inner_fitness(X, y, ind) for ind in pop])
        ranks = np.argsort(fitness)
        new_pop = pop.copy()
        for i, idx in enumerate(ranks):
            if i == 0:
                continue
            leader = pop[ranks[i - 1]]
            new_pop[idx] = np.where(np.random.rand(D) < 0.5, leader, pop[idx])
        pop = new_pop
    fitness = np.array([inner_fitness(X, y, ind) for ind in pop])
    return np.where(pop[np.argmin(fitness)] == 1)[0]

# ----- IA-FLFS (simplified clonal selection) -----
def fs_ia_flfs(X, y, pop_size=15, max_iter=15):
    np.random.seed(SEED)
    D = X.shape[1]
    mi = mutual_info_classif(X, y, random_state=SEED)
    mi_norm = (mi - mi.min()) / (mi.max() - mi.min() + 1e-10)
    pop = np.array([(np.random.rand(D) < mi_norm).astype(int) for _ in range(pop_size)])
    fitness = np.array([inner_fitness(X, y, p) for p in pop])
    best = pop[np.argmin(fitness)].copy()
    best_fit = np.min(fitness)
    for _ in range(max_iter):
        for i in range(pop_size):
            clone = pop[i].copy()
            n_flip = np.random.randint(1, max(2, D // 100))
            flip_idx = np.random.choice(D, n_flip, replace=False)
            clone[flip_idx] = 1 - clone[flip_idx]
            new_fit = inner_fitness(X, y, clone)
            if new_fit < fitness[i]:
                pop[i] = clone
                fitness[i] = new_fit
                if new_fit < best_fit:
                    best_fit = new_fit
                    best = clone.copy()
    return np.where(best == 1)[0]

# ----- MIGWO -----
def levy_flight(dim, beta=1.5):
    sigma_u = ((math.gamma(1 + beta) * np.sin(np.pi * beta / 2)) /
               (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = np.random.normal(0, sigma_u, size=dim)
    v = np.random.normal(0, 1, size=dim)
    return u / (np.abs(v) + 1e-10) ** (1 / beta)

def binary_transfer(x):
    s = sigmoid(x - 0.5)
    return (s > np.random.rand(len(x))).astype(int)

def fs_migwo(X, y, num_agents=20, max_iter=15):
    np.random.seed(SEED)
    dim = X.shape[1]
    importance = mutual_info_classif(X, y, random_state=SEED)
    top = np.argsort(-importance)[:int(0.3 * dim)]
    positions = np.zeros((num_agents, dim))
    for i in range(num_agents):
        positions[i, np.random.choice(top, len(top) // 2, replace=False)] = 1
    alpha_pos = np.zeros(dim)
    beta_pos = np.zeros(dim)
    delta_pos = np.zeros(dim)
    alpha_s = beta_s = delta_s = float('inf')
    for t in range(max_iter):
        a = 2 - t * (2 / max_iter)
        for i in range(num_agents):
            f = inner_fitness(X, y, positions[i].astype(int))
            if f < alpha_s:
                delta_s, delta_pos = beta_s, beta_pos.copy()
                beta_s, beta_pos = alpha_s, alpha_pos.copy()
                alpha_s, alpha_pos = f, positions[i].copy()
            elif f < beta_s:
                delta_s, delta_pos = beta_s, beta_pos.copy()
                beta_s, beta_pos = f, positions[i].copy()
            elif f < delta_s:
                delta_s, delta_pos = f, positions[i].copy()
        for i in range(num_agents):
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X1 = alpha_pos - (2*a*r1 - a) * np.abs(2*r2 * alpha_pos - positions[i])
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X2 = beta_pos - (2*a*r1 - a) * np.abs(2*r2 * beta_pos - positions[i])
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X3 = delta_pos - (2*a*r1 - a) * np.abs(2*r2 * delta_pos - positions[i])
            positions[i] = binary_transfer((X1 + X2 + X3) / 3)
        alpha_pos = binary_transfer(alpha_pos + 0.01 * levy_flight(dim))
    return np.where(alpha_pos == 1)[0]

# ----- PSO-CSM (simplified) -----
def fs_pso_csm(X, y, n_particles=20, max_iter=20):
    np.random.seed(SEED)
    D = X.shape[1]
    mi = mutual_info_classif(X, y, random_state=SEED)
    mi_norm = (mi - mi.min()) / (mi.max() - mi.min() + 1e-10)
    pop = np.array([(np.random.rand(D) < mi_norm).astype(float) for _ in range(n_particles)])
    velocity = np.zeros_like(pop)

    def fit(p):
        mask = (p > 0.6).astype(int)
        return inner_fitness(X, y, mask)

    pbest = pop.copy()
    pbest_scores = np.array([fit(p) for p in pop])
    gbest = pbest[np.argmin(pbest_scores)].copy()
    gbest_score = np.min(pbest_scores)
    for t in range(max_iter):
        w = 0.9 - 0.5 * (t / max_iter)
        c = 1.49445
        r1 = np.random.rand(*pop.shape)
        r2 = np.random.rand(*pop.shape)
        velocity = w * velocity + c * r1 * (pbest - pop) + c * r2 * (gbest - pop)
        pop = np.clip(pop + velocity, 0, 1)
        for i, p in enumerate(pop):
            s = fit(p)
            if s < pbest_scores[i]:
                pbest[i] = p.copy()
                pbest_scores[i] = s
                if s < gbest_score:
                    gbest = p.copy()
                    gbest_score = s
    return np.where(gbest > 0.6)[0]

# ----- PSTD-CCEA (simplified) -----
def compute_vip(pls, p):
    t = pls.x_scores_
    w = pls.x_weights_
    q = pls.y_loadings_
    s = np.sum(t**2, axis=0) * np.sum(q**2, axis=0)
    total = s.sum()
    h = w.shape[1]
    vip = np.zeros(p)
    for i in range(p):
        weight = np.array([(w[i, j] / np.linalg.norm(w[:, j]))**2 for j in range(h)])
        vip[i] = np.sqrt(p * np.sum(s * weight) / total)
    return vip

def fs_pstd_ccea(X, y, max_gen=15, pop_size=20):
    np.random.seed(SEED)
    D = X.shape[1]
    pls = PLSRegression(n_components=5)
    pls.fit(X, y)
    vip = compute_vip(pls, D)
    selected_idx = np.where(vip >= np.quantile(vip, 0.4))[0]
    if len(selected_idx) < 5:
        selected_idx = np.argsort(-vip)[:max(20, D // 50)]
    n_clusters = min(5, max(2, len(selected_idx) // 5))
    kmeans = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=5).fit(X[:, selected_idx].T)
    clusters = [selected_idx[kmeans.labels_ == i] for i in range(n_clusters)]
    population = [[np.random.randint(0, 2, len(c)) for c in clusters] for _ in range(pop_size)]
    best_solution = list(selected_idx)
    best_fit_acc = -1
    for gen in range(max_gen):
        fits = []
        for ind in population:
            sel = []
            for i, bs in enumerate(ind):
                sel.extend(clusters[i][bs == 1])
            if len(sel) == 0:
                fits.append(0)
                continue
            try:
                f = cross_val_score(KNeighborsClassifier(n_neighbors=5),
                                    X[:, sel], y, cv=3, n_jobs=2).mean()
            except Exception:
                f = 0
            fits.append(f)
            if f > best_fit_acc:
                best_fit_acc = f
                best_solution = sel
        sorted_idx = np.argsort(fits)[-max(2, pop_size // 2):]
        new_pop = []
        for _ in range(pop_size):
            i1, i2 = np.random.choice(sorted_idx, 2, replace=True)
            p1, p2 = population[i1], population[i2]
            child = []
            for c in range(len(clusters)):
                ch = np.where(np.random.rand(len(p1[c])) < 0.5, p1[c], p2[c])
                mut = np.random.rand(len(ch)) < 0.05
                ch[mut] = 1 - ch[mut]
                child.append(ch)
            new_pop.append(child)
        population = new_pop
    return np.array(best_solution) if len(best_solution) > 0 else selected_idx

# ============================================================
#  Runner
# ============================================================
def run_method(name, fs_func, X, y):
    print(f"\n  [{name}] Running...", flush=True)
    t0 = time.time()
    try:
        sel = fs_func(X, y)
    except Exception as e:
        print(f"  [{name}] FAILED: {e}", flush=True)
        return {'method': name, 'error': str(e), 'time_s': time.time() - t0}
    t_method = time.time() - t0
    print(f"  [{name}] FS done in {t_method:.1f}s, "
          f"selected {len(sel)} features. Evaluating...", flush=True)
    metrics = evaluate_selection(X, y, sel)
    if metrics is None:
        return {'method': name, 'time_s': t_method, 'error': 'no_features_selected'}
    metrics['method'] = name
    metrics['time_s'] = t_method
    print(f"  [{name}] AUC={metrics['auc_mean']:.4f}±{metrics['auc_std']:.4f}  "
          f"Acc={metrics['acc_mean']:.4f}  F1={metrics['f1_mean']:.4f}  "
          f"MCC={metrics['mcc_mean']:.4f}  feats={metrics['n_features']}",
          flush=True)
    return metrics

def run_all_methods(name, csv_path):
    print(f"\n{'='*70}\n  {name}\n{'='*70}", flush=True)
    X, y = load_data(csv_path)
    print(f"  Loaded: X={X.shape}, positives={int(y.sum())}/{len(y)}", flush=True)

    methods = [
        ('No_Selection',  lambda X, y: np.arange(X.shape[1])),
        ('Chi2',          lambda X, y: fs_chi2(X, y, k=128)),
        ('MI',            lambda X, y: fs_mi(X, y, k=128)),
        ('L1_Lasso',      lambda X, y: fs_l1(X, y)),
        ('RandomForest',  lambda X, y: fs_rf(X, y, k=200)),
        ('RFE',           lambda X, y: fs_rfe(X, y, k=200)),
        ('APPSO',         fs_appso),
        ('EMSWOA',        fs_emswoa),
        ('HMOFA',         fs_hmofa),
        ('IA_FLFS',       fs_ia_flfs),
        ('MIGWO',         fs_migwo),
        ('PSO_CSM',       fs_pso_csm),
        ('PSTD_CCEA',     fs_pstd_ccea),
    ]

    results = {}
    for method_name, func in methods:
        results[method_name] = run_method(method_name, func, X, y)
        # Save intermediate progress after each method
        with open(f'fs_comparison_partial_{name.lower()}.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
    return results

if __name__ == '__main__':
    overall_t0 = time.time()
    all_results = {}
    for name, csv in [('B3DB', 'b3db_preprocessed.csv'),
                      ('Ames', 'ames_preprocessed.csv')]:
        all_results[name] = run_all_methods(name, csv)
        with open('fs_comparison_results.json', 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
    print(f"\n\nTotal time: {(time.time() - overall_t0) / 60:.1f} min")
    print("Results saved to fs_comparison_results.json")