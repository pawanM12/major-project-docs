"""
THDOA-CAMGWO Ablation Study
Run after main experiments complete.
Tests 4 variants to prove each stage contributes.
Estimated time: 3-4 hours
"""

import numpy as np
import pandas as pd
import json, os, time, warnings
from pathlib import Path
from scipy.stats import wilcoxon
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — same as main experiments
# ─────────────────────────────────────────────────────────────────────────────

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
    'n_ablation_runs'   : 10,
    'random_seed_base'  : 42,
    'output_dir'        : 'results_ablation',
}


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_preprocess(csv_path, label_col='active', missing_thresh=0.20):
    print(f"  Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    if label_col not in df.columns:
        raise ValueError(f"Column '{label_col}' not found.")
    y  = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col])
    df = df.select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df) * (1 - missing_thresh)))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    X  = MinMaxScaler().fit_transform(df.values)
    feature_names = list(df.columns)
    print(f"    Compounds: {X.shape[0]} | Features: {X.shape[1]}")
    return X, y, feature_names


# ─────────────────────────────────────────────────────────────────────────────
# SMOTE HELPER
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# BINARISATION
# ─────────────────────────────────────────────────────────────────────────────

def binarize(position):
    transfer = np.abs(np.tanh(position - 0.5))
    return (np.random.rand(len(position)) < transfer).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# FITNESS
# ─────────────────────────────────────────────────────────────────────────────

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


def get_rf_auc(mask, X, y, run_id, cfg):
    """Get RF AUC with SMOTE on selected features."""
    if np.sum(mask) == 0:
        return None
    X_sel = X[:, mask == 1]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y, test_size=0.2, stratify=y,
        random_state=cfg['random_seed_base'] + run_id)
    X_tr_b, y_tr_b, _ = apply_smote(
        X_tr, y_tr, random_state=cfg['random_seed_base'] + run_id)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr_b, y_tr_b)
    try:
        return roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1])
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ALGORITHM STAGES
# ─────────────────────────────────────────────────────────────────────────────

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
    freq      = np.mean(binary_agents, axis=0)
    su_norm   = su_scores / (su_scores.max() + 1e-8)
    freq_norm = freq / (freq.max() + 1e-8)
    combined  = 0.5 * freq_norm + 0.5 * su_norm
    threshold = np.percentile(combined, 20)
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
    current_r    = r

    for t in range(T):
        new_agents = agents.copy()
        for i in range(n_agents):
            nb_idx        = np.random.choice([j for j in range(n_agents) if j != i], 3, replace=False)
            nb_mean       = np.mean(agents[nb_idx], axis=0)
            new_agents[i] = np.clip(agents[i] + current_r * (nb_mean - agents[i]), 0, 1)

        current_r *= cooling
        new_fits   = np.array([evaluate(binarize(a), X, y, alpha, cv_folds, cfg) for a in new_agents])

        improved         = new_fits < fits
        agents[improved] = new_agents[improved]
        fits[improved]   = new_fits[improved]

        curr_best = np.argmin(fits)
        if fits[curr_best] < best_fitness:
            best_agent   = agents[curr_best].copy()
            best_fitness = fits[curr_best]

        if (t + 1) % prune_ev == 0:
            agents = thdoa_space_reduction(agents, su_scores)

    return best_agent, best_fitness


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
    idx  = np.argsort(fits)
    aw, bw, dw = wolves[idx[0]], wolves[idx[1]], wolves[idx[2]]
    new_wolves = np.array([gwo_position_update(w, aw, bw, dw, a) for w in wolves])
    return new_wolves, aw.copy(), fits[idx[0]]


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

    for t in range(T):
        a = 2 * np.cos(np.pi * t / (2 * T))
        swarm_bests = []

        for s in range(n_swarms):
            swarms[s], alpha_w, alpha_fit = update_one_swarm(swarms[s], X, y, a, alpha, cv_folds, cfg)
            swarm_bests.append(alpha_w.copy())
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

    return global_best, global_best_fit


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

        if not removed_any:
            break

    return current_mask


# ─────────────────────────────────────────────────────────────────────────────
# ABLATION VARIANTS
# ─────────────────────────────────────────────────────────────────────────────

def run_variant(X, y, su_scores, alpha, cv_folds, cfg, variant, run_id):
    """
    Variant 1: THDOA only — no Stage 2, no pruning
    Variant 2: CAMGWO only — random init, no warm-start from Stage 1
    Variant 3: THDOA + CAMGWO — no greedy pruning
    Variant 4: Full pipeline — all 3 stages (your complete algorithm)
    """
    np.random.seed(cfg['random_seed_base'] + run_id + 500)
    d = X.shape[1]

    if variant == 1:
        # THDOA only
        warm, _ = thdoa_stage1(X, y, su_scores, alpha, cv_folds, cfg)
        mask = binarize(warm)

    elif variant == 2:
        # CAMGWO only — random start, no warm-start
        rand_start = np.random.rand(d)
        best, _    = camgwo_stage2(X, y, rand_start, su_scores, alpha, cv_folds, cfg)
        mask = binarize(best)

    elif variant == 3:
        # THDOA + CAMGWO — no pruning
        warm, _  = thdoa_stage1(X, y, su_scores, alpha, cv_folds, cfg)
        best, _  = camgwo_stage2(X, y, warm, su_scores, alpha, cv_folds, cfg)
        mask = binarize(best)

    else:
        # Full pipeline — all 3 stages
        warm, _  = thdoa_stage1(X, y, su_scores, alpha, cv_folds, cfg)
        best, _  = camgwo_stage2(X, y, warm, su_scores, alpha, cv_folds, cfg)
        raw      = binarize(best)
        mask = greedy_pruning(raw, X, y, su_scores, alpha, cv_folds, cfg)

    knn_acc = get_accuracy(mask, X, y, cv_folds, cfg['knn_k'])
    rf_auc  = get_rf_auc(mask, X, y, run_id, cfg)
    n_feat  = int(np.sum(mask))

    return knn_acc, rf_auc, n_feat


# ─────────────────────────────────────────────────────────────────────────────
# RUN ABLATION FOR ONE DATASET
# ─────────────────────────────────────────────────────────────────────────────

def run_ablation(dataset_name, csv_path, alpha, cv_folds, cfg):
    print(f"\n{'='*60}")
    print(f"  ABLATION — {dataset_name}")
    print(f"{'='*60}")

    X, y, _ = load_and_preprocess(csv_path)
    su_scores = mutual_info_classif(X, y, random_state=42)
    su_scores = su_scores / (su_scores.max() + 1e-8)
    os.makedirs(cfg['output_dir'], exist_ok=True)

    n_runs  = cfg['n_ablation_runs']
    labels  = {
        1: 'THDOA_only',
        2: 'CAMGWO_only',
        3: 'No_Pruning',
        4: 'Full'
    }

    accs  = {v: [] for v in range(1, 5)}
    aucs  = {v: [] for v in range(1, 5)}
    feats = {v: [] for v in range(1, 5)}

    for run_id in range(n_runs):
        print(f"\n  Run {run_id+1}/{n_runs}:")
        for v in range(1, 5):
            t = time.time()
            acc, auc, nf = run_variant(
                X, y, su_scores, alpha, cv_folds, cfg, v, run_id)
            accs[v].append(acc)
            aucs[v].append(auc if auc is not None else 0.0)
            feats[v].append(nf)
            auc_str = f"{auc:.4f}" if auc is not None else "N/A"
            print(f"    {labels[v]:<15}: KNN={acc:.4f} | "
                  f"RF AUC={auc_str} | feat={nf} | "
                  f"time={time.time()-t:.0f}s")

        # Save checkpoint after each run
        checkpoint = {
            'dataset': dataset_name,
            'runs_completed': run_id + 1,
            'accs' : {str(k): v for k, v in accs.items()},
            'aucs' : {str(k): v for k, v in aucs.items()},
            'feats': {str(k): v for k, v in feats.items()},
        }
        with open(os.path.join(cfg['output_dir'],
                  f"{dataset_name.lower()}_ablation_checkpoint.json"), 'w') as f:
            json.dump(checkpoint, f, indent=2)

    # ── Wilcoxon signed-rank tests ────────────────────────────────────────────
    print(f"\n  ── Wilcoxon Tests (KNN Accuracy) ──────────────────────────")
    pvals_acc = {}
    for v, name in [(1,'THDOA_only'), (2,'CAMGWO_only'), (3,'No_Pruning')]:
        try:
            _, p = wilcoxon(accs[4], accs[v])
            sig  = "✅ p<0.05 SIGNIFICANT" if p < 0.05 else "❌ not significant"
            print(f"    Full vs {name:<15}: p={p:.4f}  {sig}")
            pvals_acc[f'full_vs_{name}'] = round(p, 4)
        except Exception as e:
            print(f"    Full vs {name}: {e}")
            pvals_acc[f'full_vs_{name}'] = None

    print(f"\n  ── Wilcoxon Tests (RF AUC) ────────────────────────────────")
    pvals_auc = {}
    for v, name in [(1,'THDOA_only'), (2,'CAMGWO_only'), (3,'No_Pruning')]:
        try:
            _, p = wilcoxon(aucs[4], aucs[v])
            sig  = "✅ p<0.05 SIGNIFICANT" if p < 0.05 else "❌ not significant"
            print(f"    Full vs {name:<15}: p={p:.4f}  {sig}")
            pvals_auc[f'full_vs_{name}'] = round(p, 4)
        except Exception as e:
            print(f"    Full vs {name}: {e}")
            pvals_auc[f'full_vs_{name}'] = None

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n  ── Ablation Summary — {dataset_name} ──────────────────────")
    print(f"  {'Variant':<18} {'KNN Acc':>10} {'RF AUC':>10} {'Features':>10}")
    print(f"  {'-'*50}")

    results = {}
    for v, name in labels.items():
        mean_acc  = round(np.mean(accs[v]),  4)
        std_acc   = round(np.std(accs[v]),   4)
        mean_auc  = round(np.mean(aucs[v]),  4)
        std_auc   = round(np.std(aucs[v]),   4)
        mean_feat = round(np.mean(feats[v]), 1)
        marker    = " ← YOUR ALGORITHM" if v == 4 else ""
        print(f"  {name:<18}: {mean_acc:.4f}±{std_acc:.4f}  "
              f"{mean_auc:.4f}±{std_auc:.4f}  {mean_feat:>8.1f}{marker}")
        results[name] = {
            'knn_acc_mean' : mean_acc,
            'knn_acc_std'  : std_acc,
            'rf_auc_mean'  : mean_auc,
            'rf_auc_std'   : std_auc,
            'feat_mean'    : mean_feat,
        }

    results['wilcoxon_knn_acc'] = pvals_acc
    results['wilcoxon_rf_auc']  = pvals_auc

    out = os.path.join(cfg['output_dir'],
                        f"{dataset_name.lower()}_ablation.json")
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved: {out}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    start_time = time.time()
    print("\n" + "="*60)
    print("  THDOA-CAMGWO — ABLATION STUDY")
    print(f"  4 variants × {CONFIG['n_ablation_runs']} runs each")
    print(f"  Datasets: B3DB + Ames")
    print(f"  Estimated time: 3-4 hours")
    print(f"  Checkpoint saved after every run")
    print("="*60)

    all_results = {}

    if Path(CONFIG['b3db_path']).exists():
        all_results['B3DB'] = run_ablation(
            'B3DB', CONFIG['b3db_path'],
            alpha    = CONFIG['alpha_b3db'],
            cv_folds = CONFIG['cv_folds_b3db'],
            cfg      = CONFIG)
    else:
        print(f"[SKIP] {CONFIG['b3db_path']} not found")

    if Path(CONFIG['ames_path']).exists():
        all_results['Ames'] = run_ablation(
            'Ames', CONFIG['ames_path'],
            alpha    = CONFIG['alpha_ames'],
            cv_folds = CONFIG['cv_folds_ames'],
            cfg      = CONFIG)
    else:
        print(f"[SKIP] {CONFIG['ames_path']} not found")

    total_time = time.time() - start_time

    print(f"\n\n{'='*60}")
    print("  ABLATION RESULTS SUMMARY")
    print(f"{'='*60}")

    for ds, res in all_results.items():
        print(f"\n  {ds}:")
        print(f"  {'Variant':<18} {'KNN Acc':>12} {'RF AUC':>12} {'Features':>10}")
        print(f"  {'-'*55}")
        for name in ['THDOA_only', 'CAMGWO_only', 'No_Pruning', 'Full']:
            if name in res:
                r = res[name]
                marker = " ★" if name == 'Full' else ""
                print(f"  {name:<18}: {r['knn_acc_mean']:.4f}±{r['knn_acc_std']:.4f}  "
                      f"{r['rf_auc_mean']:.4f}±{r['rf_auc_std']:.4f}  "
                      f"{r['feat_mean']:>8.1f}{marker}")

        print(f"\n  Wilcoxon p-values (KNN Acc):")
        for k, v in res.get('wilcoxon_knn_acc', {}).items():
            sig = "✅" if v and v < 0.05 else "❌"
            print(f"    {sig} {k}: p={v}")

        print(f"\n  Wilcoxon p-values (RF AUC):")
        for k, v in res.get('wilcoxon_rf_auc', {}).items():
            sig = "✅" if v and v < 0.05 else "❌"
            print(f"    {sig} {k}: p={v}")

    print(f"\n  Total runtime: {total_time/3600:.1f} hours")
    print(f"  Results saved: {CONFIG['output_dir']}/")


if __name__ == '__main__':
    main()