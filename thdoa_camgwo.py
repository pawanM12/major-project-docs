"""
THDOA-CAMGWO: Thermodynamic Heat Diffusion Optimisation Algorithm
             with Chaotic Adaptive Multi-swarm Grey Wolf Optimiser

FULL RUN WITH SMOTE — FIXED VERSION
"""

import numpy as np
import pandas as pd
import json, os, time, warnings
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

CONFIG = {
    'b3db_path'         : 'b3db_preprocessed.csv',
    'ames_path'         : 'ames_preprocessed.csv',
    'thdoa_agents'      : 20,
    'thdoa_iters'       : 30,
    'thdoa_r'           : 0.1,
    'thdoa_cooling'     : 0.99,
    'thdoa_prune_every' : 10,
    'n_swarms'          : 3,
    'wolves_per_swarm'  : 7,
    'camgwo_iters'      : 30,
    'exchange_every'    : 10,
    'obl_every'         : 5,
    'obl_rate'          : 0.3,
    'prune_tol'         : 0.001,
    'prune_passes'      : 2,
    'alpha_b3db'        : 0.9,
    'alpha_ames'        : 0.9,
    'cv_folds_b3db'     : 5,
    'cv_folds_ames'     : 5,
    'svm_C'             : 1.0,
    'svm_gamma'         : 'scale',
    'knn_k'             : 5,
    'n_runs'            : 10,
    'random_seed_base'  : 42,
    'output_dir'        : 'results_smote',
}


def load_and_preprocess(csv_path, label_col='active', missing_thresh=0.20):
    print(f"  Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    if label_col not in df.columns:
        raise ValueError(f"Column '{label_col}' not found. Last 5: {df.columns.tolist()[-5:]}")
    y  = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col])
    df = df.select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df) * (1 - missing_thresh)))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    X  = MinMaxScaler().fit_transform(df.values)
    feature_names = list(df.columns)
    print(f"    Compounds: {X.shape[0]} | Features: {X.shape[1]}")
    print(f"    Class balance: {np.bincount(y)} (pos={np.mean(y)*100:.1f}%)")
    return X, y, feature_names


def apply_smote(X_tr, y_tr, random_state=42):
    try:
        min_samples = np.bincount(y_tr).min()
        k = min(5, min_samples - 1)
        if k < 1:
            return X_tr, y_tr, False
        sm = SMOTE(random_state=random_state, k_neighbors=k)
        X_bal, y_bal = sm.fit_resample(X_tr, y_tr)
        return X_bal, y_bal, True
    except Exception:
        return X_tr, y_tr, False


def binarize(position):
    transfer = np.abs(np.tanh(position - 0.5))
    return (np.random.rand(len(position)) < transfer).astype(int)


def fitness_knn(mask, X, y, alpha, cv_folds=5, k=5):
    if np.sum(mask) == 0:
        return 1.0
    X_sel = X[:, mask == 1]
    clf   = KNeighborsClassifier(n_neighbors=k)
    cv    = StratifiedKFold(n_splits=cv_folds, shuffle=True,
                             random_state=np.random.randint(10000))
    acc   = np.mean(cross_val_score(clf, X_sel, y, cv=cv))
    return alpha * (1 - acc) + (1 - alpha) * (np.sum(mask) / len(mask))


def get_accuracy(mask, X, y, cv_folds, k=5):
    if np.sum(mask) == 0:
        return 0.0
    X_sel = X[:, mask == 1]
    clf   = KNeighborsClassifier(n_neighbors=k)
    cv    = StratifiedKFold(n_splits=cv_folds, shuffle=True,
                             random_state=np.random.randint(10000))
    return np.mean(cross_val_score(clf, X_sel, y, cv=cv))


def evaluate(mask, X, y, alpha, cv_folds, cfg):
    return fitness_knn(mask, X, y, alpha, cv_folds, cfg['knn_k'])


def sine_chaotic_init(n_agents, d, su_scores=None):
    agents = np.zeros((n_agents, d))
    x = np.random.rand()
    for i in range(n_agents):
        seq = np.zeros(d)
        for j in range(d):
            x = np.abs(np.sin(np.pi * x))
            seq[j] = x
        if su_scores is not None:
            su_norm   = su_scores / (su_scores.max() + 1e-8)
            agents[i] = seq * (0.3 + 0.7 * su_norm)
        else:
            agents[i] = seq
    return np.clip(agents, 0, 1)


def thdoa_space_reduction(agents, su_scores):
    binary_agents = np.array([binarize(a) for a in agents])
    freq          = np.mean(binary_agents, axis=0)
    su_norm       = su_scores / (su_scores.max() + 1e-8)
    freq_norm     = freq / (freq.max() + 1e-8)
    combined      = 0.5 * freq_norm + 0.5 * su_norm
    threshold     = np.percentile(combined, 20)
    agents[:, combined < threshold] *= 0.5
    return agents


def thdoa_stage1(X, y, su_scores, alpha, cv_folds, cfg):
    n_agents = cfg['thdoa_agents']
    T        = cfg['thdoa_iters']
    r        = cfg['thdoa_r']
    cooling  = cfg['thdoa_cooling']
    prune_ev = cfg['thdoa_prune_every']
    d        = X.shape[1]

    agents = sine_chaotic_init(n_agents, d, su_scores)
    fits   = np.array([evaluate(binarize(a), X, y, alpha, cv_folds, cfg) for a in agents])

    best_idx     = np.argmin(fits)
    best_agent   = agents[best_idx].copy()
    best_fitness = fits[best_idx]
    convergence  = []
    current_r    = r

    for t in range(T):
        new_agents = agents.copy()
        for i in range(n_agents):
            nb_idx        = np.random.choice([j for j in range(n_agents) if j != i], 3, replace=False)
            nb_mean       = np.mean(agents[nb_idx], axis=0)
            new_agents[i] = np.clip(agents[i] + current_r * (nb_mean - agents[i]), 0, 1)

        current_r *= cooling

        new_fits = np.array([evaluate(binarize(a), X, y, alpha, cv_folds, cfg) for a in new_agents])

        improved         = new_fits < fits
        agents[improved] = new_agents[improved]
        fits[improved]   = new_fits[improved]

        curr_best = np.argmin(fits)
        if fits[curr_best] < best_fitness:
            best_agent   = agents[curr_best].copy()
            best_fitness = fits[curr_best]

        convergence.append(float(best_fitness))

        if (t + 1) % prune_ev == 0:
            agents = thdoa_space_reduction(agents, su_scores)

        if (t + 1) % 10 == 0:
            print(f"    THDOA {t+1}/{T} | fit={best_fitness:.4f} | feat={np.sum(binarize(best_agent))}")

    return best_agent, best_fitness, convergence


def gwo_position_update(wolf, alpha_w, beta_w, delta_w, a):
    new_pos = np.zeros(len(wolf))
    for leader in [alpha_w, beta_w, delta_w]:
        r1      = np.random.rand(len(wolf))
        r2      = np.random.rand(len(wolf))
        A       = 2 * a * r1 - a
        C       = 2 * r2
        D       = np.abs(C * leader - wolf)
        new_pos += leader - A * D
    return np.clip(new_pos / 3, 0, 1)


def update_one_swarm(wolves, X, y, a, alpha, cv_folds, cfg):
    fits = np.array([evaluate(binarize(w), X, y, alpha, cv_folds, cfg) for w in wolves])
    sorted_idx = np.argsort(fits)
    alpha_w    = wolves[sorted_idx[0]]
    beta_w     = wolves[sorted_idx[1]]
    delta_w    = wolves[sorted_idx[2]]
    new_wolves = np.array([gwo_position_update(w, alpha_w, beta_w, delta_w, a) for w in wolves])
    return new_wolves, alpha_w.copy(), fits[sorted_idx[0]]


def apply_quasi_obl(wolves, X, y, alpha, cv_folds, cfg, obl_rate):
    fits      = np.array([evaluate(binarize(w), X, y, alpha, cv_folds, cfg) for w in wolves])
    worst_idx = np.argsort(fits)[::-1]
    n_apply   = max(1, int(len(wolves) * obl_rate))
    new_wolves = wolves.copy()
    for idx in worst_idx[:n_apply]:
        r         = np.random.rand(wolves.shape[1])
        candidate = np.clip(wolves[idx] + r * (1.0 - 2 * wolves[idx]), 0, 1)
        cand_fit  = evaluate(binarize(candidate), X, y, alpha, cv_folds, cfg)
        if cand_fit < fits[idx]:
            new_wolves[idx] = candidate
    return new_wolves


def camgwo_stage2(X, y, warm_start, su_scores, alpha, cv_folds, cfg):
    n_swarms   = cfg['n_swarms']
    wolves_per = cfg['wolves_per_swarm']
    T          = cfg['camgwo_iters']
    exchange_ev= cfg['exchange_every']
    obl_ev     = cfg['obl_every']
    obl_rate   = cfg['obl_rate']
    d          = X.shape[1]

    s0 = np.clip(np.tile(warm_start, (wolves_per, 1)) + np.random.normal(0, 0.05, (wolves_per, d)), 0, 1)
    s1 = sine_chaotic_init(wolves_per, d, su_scores)
    s2 = np.clip(np.tile(1.0 - warm_start, (wolves_per, 1)) + np.random.normal(0, 0.05, (wolves_per, d)), 0, 1)
    swarms = [s0, s1, s2]

    global_best     = warm_start.copy()
    global_best_fit = evaluate(binarize(warm_start), X, y, alpha, cv_folds, cfg)
    convergence     = []

    for t in range(T):
        a = 2 * np.cos(np.pi * t / (2 * T))
        swarm_bests = []
        swarm_fits  = []

        for s in range(n_swarms):
            swarms[s], alpha_w, alpha_fit = update_one_swarm(swarms[s], X, y, a, alpha, cv_folds, cfg)
            swarm_bests.append(alpha_w.copy())
            swarm_fits.append(alpha_fit)
            if alpha_fit < global_best_fit:
                global_best     = alpha_w.copy()
                global_best_fit = alpha_fit

        if (t + 1) % obl_ev == 0:
            for s in range(n_swarms):
                swarms[s] = apply_quasi_obl(swarms[s], X, y, alpha, cv_folds, cfg, obl_rate)

        if (t + 1) % exchange_ev == 0:
            for s in range(n_swarms):
                fits      = np.array([evaluate(binarize(w), X, y, alpha, cv_folds, cfg) for w in swarms[s]])
                worst_idx = np.argmax(fits)
                donor     = (s + 1) % n_swarms
                swarms[s][worst_idx] = swarm_bests[donor].copy()

        convergence.append(float(global_best_fit))

        if (t + 1) % 10 == 0:
            print(f"    CAMGWO {t+1}/{T} | fit={global_best_fit:.4f} | feat={np.sum(binarize(global_best))}")

    return global_best, global_best_fit, convergence


def greedy_pruning(mask, X, y, su_scores, alpha, cv_folds, cfg):
    tol    = cfg['prune_tol']
    n_pass = cfg['prune_passes']

    current_mask = mask.copy()
    current_acc  = get_accuracy(current_mask, X, y, cv_folds, cfg['knn_k'])

    for pass_num in range(n_pass):
        selected = np.where(current_mask == 1)[0]
        if len(selected) <= 1:
            break
        sorted_order = selected[np.argsort(su_scores[selected])]
        removed_any  = False

        for feat_idx in sorted_order:
            test_mask = current_mask.copy()
            test_mask[feat_idx] = 0
            if np.sum(test_mask) == 0:
                continue
            test_acc = get_accuracy(test_mask, X, y, cv_folds, cfg['knn_k'])
            if test_acc >= current_acc - tol:
                current_mask = test_mask
                current_acc  = test_acc
                removed_any  = True

        print(f"    Pruning pass {pass_num+1}: {np.sum(current_mask)} features remaining")
        if not removed_any:
            break

    return current_mask


def fmt_auc(val):
    """Safely format AUC value."""
    return f"{val:.4f}" if val is not None else "N/A"


def eval_for_baseline(mask, X, y, cv_folds, cfg, label):
    """Evaluate a baseline mask with SMOTE."""
    acc   = get_accuracy(mask, X, y, cv_folds, cfg['knn_k'])
    X_sel = X[:, mask == 1] if np.sum(mask) > 0 else X
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y, test_size=0.2, stratify=y, random_state=42)
    X_tr_b, y_tr_b, _ = apply_smote(X_tr, y_tr, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr_b, y_tr_b)
    rf_acc = rf.score(X_te, y_te)
    try:
        rf_auc = roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1])
    except Exception:
        rf_auc = None
    print(f"    {label:<22}: KNN={acc:.4f} | RF={rf_acc:.4f} | "
          f"AUC={fmt_auc(rf_auc)} | feat={int(np.sum(mask))}")
    return {
        'knn_accuracy': round(acc,    4),
        'rf_accuracy' : round(rf_acc, 4),
        'rf_auc'      : round(rf_auc, 4) if rf_auc is not None else None,
        'n_features'  : int(np.sum(mask)),
    }


def run_baselines(X, y, alpha, cv_folds, cfg, dataset_name):
    print(f"\n  ── Baselines ({dataset_name}) ─────────────────────────────")
    d  = X.shape[1]
    su = mutual_info_classif(X, y, random_state=42)
    results = {}

    # 1. No selection
    results['no_selection'] = eval_for_baseline(
        np.ones(d, dtype=int), X, y, cv_folds, cfg, 'No Selection')

    # 2. MI Filter top 20%
    top20   = np.argsort(su)[::-1][:int(0.20 * d)]
    mi_mask = np.zeros(d, dtype=int)
    mi_mask[top20] = 1
    results['mi_filter_20pct'] = eval_for_baseline(
        mi_mask, X, y, cv_folds, cfg, 'MI Filter 20%')

    # 3. Standalone GWO
    print(f"    Running Standalone GWO...")
    wolves = np.random.rand(30, d)
    gbest  = wolves[0].copy()
    gfit   = 1.0
    for t in range(50):
        a_t  = 2 - t * (2/50)
        fits = np.array([evaluate(binarize(w), X, y, alpha, cv_folds, cfg) for w in wolves])
        idx  = np.argsort(fits)
        aw, bw, dw = wolves[idx[0]], wolves[idx[1]], wolves[idx[2]]
        if fits[idx[0]] < gfit:
            gbest = wolves[idx[0]].copy()
            gfit  = fits[idx[0]]
        wolves = np.array([gwo_position_update(w, aw, bw, dw, a_t) for w in wolves])
    results['standalone_gwo'] = eval_for_baseline(
        binarize(gbest), X, y, cv_folds, cfg, 'Standalone GWO')

    # 4. Standalone PSO
    print(f"    Running Standalone PSO...")
    pos = np.random.rand(30, d)
    vel = np.random.rand(30, d) * 0.1
    pb  = pos.copy()
    pf  = np.array([evaluate(binarize(p), X, y, alpha, cv_folds, cfg) for p in pos])
    gi  = np.argmin(pf)
    gp  = pb[gi].copy()
    gf  = pf[gi]
    for t in range(50):
        for i in range(30):
            r1, r2 = np.random.rand(d), np.random.rand(d)
            vel[i] = 0.7*vel[i] + 1.5*r1*(pb[i]-pos[i]) + 1.5*r2*(gp-pos[i])
            pos[i] = np.clip(pos[i] + vel[i], 0, 1)
            f = evaluate(binarize(pos[i]), X, y, alpha, cv_folds, cfg)
            if f < pf[i]:
                pb[i] = pos[i].copy()
                pf[i] = f
                if f < gf:
                    gp = pos[i].copy()
                    gf = f
    results['standalone_pso'] = eval_for_baseline(
        binarize(gp), X, y, cv_folds, cfg, 'Standalone PSO')

    return results


def run_one_experiment(X, y, feature_names, alpha, cv_folds, cfg, run_id):
    np.random.seed(cfg['random_seed_base'] + run_id)
    d       = X.shape[1]
    t_start = time.time()

    print(f"\n  ── Run {run_id+1}/{cfg['n_runs']} ──────────────────────────")

    su_scores = mutual_info_classif(X, y, random_state=42)
    su_scores = su_scores / (su_scores.max() + 1e-8)

    # Stage 1
    print(f"  [Stage 1] THDOA ({cfg['thdoa_agents']} agents, {cfg['thdoa_iters']} iters)...")
    t1 = time.time()
    warm_start, thdoa_fit, thdoa_conv = thdoa_stage1(X, y, su_scores, alpha, cv_folds, cfg)
    print(f"  ✓ Stage 1: fit={thdoa_fit:.4f} | feat={np.sum(binarize(warm_start))} | time={time.time()-t1:.0f}s")

    # Stage 2
    print(f"  [Stage 2] CAMGWO ({cfg['n_swarms']}×{cfg['wolves_per_swarm']} wolves, {cfg['camgwo_iters']} iters)...")
    t2 = time.time()
    best_wolf, camgwo_fit, camgwo_conv = camgwo_stage2(X, y, warm_start, su_scores, alpha, cv_folds, cfg)
    raw_mask = binarize(best_wolf)
    s2_impr  = (thdoa_fit - camgwo_fit) / (thdoa_fit + 1e-10) * 100
    print(f"  ✓ Stage 2: fit={camgwo_fit:.4f} | feat={np.sum(raw_mask)} | S1→S2={s2_impr:.1f}% | time={time.time()-t2:.0f}s")

    # Stage 3
    print(f"  [Stage 3] Greedy pruning...")
    t3 = time.time()
    final_mask = greedy_pruning(raw_mask, X, y, su_scores, alpha, cv_folds, cfg)
    n_sel = int(np.sum(final_mask))
    print(f"  ✓ Stage 3: {n_sel} features | time={time.time()-t3:.0f}s")

    # Final evaluation with SMOTE
    X_sel     = X[:, final_mask == 1]
    sel_names = [feature_names[i] for i in range(d) if final_mask[i] == 1]
    knn_acc   = get_accuracy(final_mask, X, y, cv_folds, cfg['knn_k'])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y, test_size=0.2, stratify=y,
        random_state=cfg['random_seed_base'] + run_id)

    X_tr_bal, y_tr_bal, smote_ok = apply_smote(
        X_tr, y_tr, random_state=cfg['random_seed_base'] + run_id)

    # SVM
    svm_clf = SVC(kernel='rbf', C=cfg['svm_C'], gamma=cfg['svm_gamma'], probability=True)
    svm_clf.fit(X_tr_bal, y_tr_bal)
    svm_acc = svm_clf.score(X_te, y_te)
    try:
        svm_auc = roc_auc_score(y_te, svm_clf.predict_proba(X_te)[:, 1])
    except Exception:
        svm_auc = None

    # RF
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr_bal, y_tr_bal)
    rf_acc = rf.score(X_te, y_te)
    try:
        rf_auc = roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1])
    except Exception:
        rf_auc = None

    total = time.time() - t_start

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  RUN {run_id+1} RESULTS (SMOTE={'ON ' if smote_ok else 'OFF'})             │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  Features : {n_sel:>4} / {d:<4} ({100*n_sel/d:5.1f}% of total)  │")
    print(f"  │  KNN Acc  : {knn_acc:.4f}                      │")
    print(f"  │  SVM Acc  : {svm_acc:.4f}                      │")
    print(f"  │  RF  Acc  : {rf_acc:.4f}                      │")
    print(f"  │  RF  AUC  : {fmt_auc(rf_auc)}                      │")
    print(f"  │  SVM AUC  : {fmt_auc(svm_auc)}                      │")
    print(f"  │  S1→S2    : {s2_impr:.1f}%                        │")
    print(f"  │  Time     : {total:>6.0f}s                      │")
    print(f"  └─────────────────────────────────────────┘")

    return {
        'run_id'             : run_id,
        'n_features_total'   : d,
        'n_features_selected': n_sel,
        'feature_reduction'  : round(1 - n_sel/d, 4),
        'selected_features'  : sel_names,
        'knn_accuracy'       : round(knn_acc, 4),
        'svm_accuracy'       : round(svm_acc, 4),
        'svm_auc'            : round(svm_auc, 4) if svm_auc is not None else None,
        'rf_accuracy'        : round(rf_acc,  4),
        'rf_auc'             : round(rf_auc,  4) if rf_auc  is not None else None,
        'smote_applied'      : smote_ok,
        'thdoa_best_fit'     : round(thdoa_fit,  4),
        'camgwo_best_fit'    : round(camgwo_fit, 4),
        's2_improvement_pct' : round(s2_impr,    2),
        'thdoa_convergence'  : thdoa_conv,
        'camgwo_convergence' : camgwo_conv,
        'total_time_s'       : round(total, 1),
    }


def run_dataset(dataset_name, csv_path, alpha, cv_folds, cfg):
    print(f"\n{'='*60}")
    print(f"  DATASET: {dataset_name}")
    print(f"{'='*60}")

    X, y, feature_names = load_and_preprocess(csv_path)
    d = X.shape[1]
    os.makedirs(cfg['output_dir'], exist_ok=True)

    baselines   = run_baselines(X, y, alpha, cv_folds, cfg, dataset_name)
    all_results = []

    for run_id in range(cfg['n_runs']):
        r = run_one_experiment(X, y, feature_names, alpha, cv_folds, cfg, run_id)
        all_results.append(r)
        checkpoint = os.path.join(cfg['output_dir'], f"{dataset_name.lower()}_checkpoint.json")
        with open(checkpoint, 'w') as f:
            json.dump({'baselines': baselines, 'runs': all_results}, f, indent=2)
        print(f"  [Checkpoint saved — run {run_id+1}/{cfg['n_runs']}]")

    knn_accs = [r['knn_accuracy']        for r in all_results]
    svm_accs = [r['svm_accuracy']        for r in all_results]
    rf_accs  = [r['rf_accuracy']         for r in all_results]
    rf_aucs  = [r['rf_auc']  for r in all_results if r['rf_auc']  is not None]
    svm_aucs = [r['svm_auc'] for r in all_results if r['svm_auc'] is not None]
    n_feats  = [r['n_features_selected'] for r in all_results]
    s2_imps  = [r['s2_improvement_pct']  for r in all_results]

    freq = {}
    for r in all_results:
        for fn in r['selected_features']:
            freq[fn] = freq.get(fn, 0) + 1
    top_features = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:20]

    summary = {
        'dataset'             : dataset_name,
        'n_compounds'         : X.shape[0],
        'n_features_original' : d,
        'n_runs'              : cfg['n_runs'],
        'smote'               : True,
        'knn_acc_mean'        : round(np.mean(knn_accs), 4),
        'knn_acc_std'         : round(np.std(knn_accs),  4),
        'knn_acc_best'        : round(np.max(knn_accs),  4),
        'svm_acc_mean'        : round(np.mean(svm_accs), 4),
        'svm_acc_std'         : round(np.std(svm_accs),  4),
        'svm_acc_best'        : round(np.max(svm_accs),  4),
        'svm_auc_mean'        : round(np.mean(svm_aucs), 4) if svm_aucs else None,
        'svm_auc_best'        : round(np.max(svm_aucs),  4) if svm_aucs else None,
        'rf_acc_mean'         : round(np.mean(rf_accs),  4),
        'rf_acc_std'          : round(np.std(rf_accs),   4),
        'rf_acc_best'         : round(np.max(rf_accs),   4),
        'rf_auc_mean'         : round(np.mean(rf_aucs),  4) if rf_aucs else None,
        'rf_auc_std'          : round(np.std(rf_aucs),   4) if rf_aucs else None,
        'rf_auc_best'         : round(np.max(rf_aucs),   4) if rf_aucs else None,
        'features_mean'       : round(np.mean(n_feats),  2),
        'features_std'        : round(np.std(n_feats),   2),
        'features_min'        : int(np.min(n_feats)),
        'features_max'        : int(np.max(n_feats)),
        'reduction_pct'       : round((1 - np.mean(n_feats)/d)*100, 2),
        's2_improvement_mean' : round(np.mean(s2_imps),  2),
        'baselines'           : baselines,
        'top_features'        : top_features,
        'runs'                : all_results,
    }

    print(f"\n{'='*60}")
    print(f"  SUMMARY — {dataset_name} ({cfg['n_runs']} runs, SMOTE=ON)")
    print(f"{'='*60}")
    print(f"  KNN Acc  : {summary['knn_acc_mean']:.4f} ± {summary['knn_acc_std']:.4f} (best={summary['knn_acc_best']:.4f})")
    print(f"  SVM Acc  : {summary['svm_acc_mean']:.4f} ± {summary['svm_acc_std']:.4f} (best={summary['svm_acc_best']:.4f})")
    print(f"  RF  Acc  : {summary['rf_acc_mean']:.4f} ± {summary['rf_acc_std']:.4f} (best={summary['rf_acc_best']:.4f})")
    if summary['rf_auc_mean']:
        print(f"  RF  AUC  : {summary['rf_auc_mean']:.4f} ± {summary['rf_auc_std']:.4f} (best={summary['rf_auc_best']:.4f})")
    print(f"  Features : {summary['features_mean']:.1f} ± {summary['features_std']:.1f} / {d} ({summary['reduction_pct']:.1f}% reduction)")
    print(f"  S2 Impr  : {summary['s2_improvement_mean']:.1f}%")
    print(f"\n  Baselines (with SMOTE):")
    for name, res in baselines.items():
        print(f"    {name:<22}: KNN={res['knn_accuracy']:.4f} | RF={res['rf_accuracy']:.4f} | AUC={fmt_auc(res.get('rf_auc'))} | feat={res['n_features']}")
    print(f"\n  Top features:")
    for fn, cnt in top_features[:10]:
        bar = '█' * cnt + '░' * (cfg['n_runs'] - cnt)
        print(f"    {bar}  {fn} ({cnt}/{cfg['n_runs']} runs)")

    out = os.path.join(cfg['output_dir'], f"{dataset_name.lower()}_results.json")
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved: {out}")
    return summary


def main():
    start_time = time.time()
    print("\n" + "="*60)
    print("  THDOA-CAMGWO — FULL RUN WITH SMOTE")
    print(f"  B3DB + Ames | alpha=0.9 | SMOTE=ON")
    print(f"  Runs={CONFIG['n_runs']} | THDOA={CONFIG['thdoa_iters']}iters | CAMGWO={CONFIG['camgwo_iters']}iters")
    print(f"  Wolves: {CONFIG['n_swarms']}×{CONFIG['wolves_per_swarm']}={CONFIG['n_swarms']*CONFIG['wolves_per_swarm']} total")
    print(f"  Estimated time: 6-7 hours | Checkpoint after every run")
    print("="*60)

    summaries = {}

    if Path(CONFIG['b3db_path']).exists():
        summaries['B3DB'] = run_dataset('B3DB', CONFIG['b3db_path'],
            alpha=CONFIG['alpha_b3db'], cv_folds=CONFIG['cv_folds_b3db'], cfg=CONFIG)
    else:
        print(f"[SKIP] {CONFIG['b3db_path']} not found")

    if Path(CONFIG['ames_path']).exists():
        summaries['Ames'] = run_dataset('Ames', CONFIG['ames_path'],
            alpha=CONFIG['alpha_ames'], cv_folds=CONFIG['cv_folds_ames'], cfg=CONFIG)
    else:
        print(f"[SKIP] {CONFIG['ames_path']} not found")

    total_time = time.time() - start_time
    if summaries:
        print(f"\n\n{'='*60}")
        print("  FINAL RESULTS TABLE (SMOTE=ON)")
        print(f"{'='*60}")
        print(f"  {'Dataset':<8} {'KNN Acc':>9} {'SVM Acc':>9} {'RF Acc':>8} {'RF AUC':>9} {'Feats':>7} {'Reduc%':>8}")
        print(f"  {'-'*62}")
        for ds, s in summaries.items():
            print(f"  {ds:<8} {s['knn_acc_mean']:>9.4f} {s['svm_acc_mean']:>9.4f} "
                  f"{s['rf_acc_mean']:>8.4f} {fmt_auc(s.get('rf_auc_mean')):>9} "
                  f"{s['features_mean']:>7.1f} {s['reduction_pct']:>7.1f}%")
        print(f"\n  B3DB published best: LDA-RASAR Acc=0.781, MegaMolBART AUC=0.88")
        print(f"  Ames published best: TDC baseline AUC=0.84")
        print(f"\n  Total runtime : {total_time/3600:.1f} hours")
        print(f"  Results saved : {CONFIG['output_dir']}/")


if __name__ == '__main__':
    main()