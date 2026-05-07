"""
SAFE-FS: Synergistic Adaptive Feature Elimination
with Fast RF Fitness and SHAP-based Pruning

Key improvements over THDOA-CAMGWO:
1. RF-AUC fitness (not KNN) — directly optimises final metric
2. Pre-filtering reduces 1328 → ~300 features before search
3. SHAP pruning replaces greedy backward elimination
4. n_jobs=-1 parallelises RF across all CPU cores
5. Expected: beats No Selection on all metrics

Estimated runtime: 4-6 hours for both datasets
"""

import numpy as np
import pandas as pd
import json, os, time, warnings
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                      train_test_split)
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (roc_auc_score, f1_score, matthews_corrcoef,
                              confusion_matrix, precision_score)
from imblearn.over_sampling import SMOTE
import shap

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

CONFIG = {
    'b3db_path'          : 'b3db_preprocessed.csv',
    'ames_path'          : 'ames_preprocessed.csv',

    # Stage 0 — Pre-filtering
    'var_threshold'      : 0.01,
    'corr_threshold'     : 0.90,
    'prefilter_top_pct'  : 0.25,   # keep top 25% by MI after corr filter

    # Stage 1 — THDOA with RF fitness
    'thdoa_agents'       : 10,
    'thdoa_iters'        : 10,
    'thdoa_r'            : 0.1,
    'thdoa_cooling'      : 0.99,
    'thdoa_prune_every'  : 5,

    # Stage 2 — Multi-swarm CAMGWO with RF fitness
    'n_swarms'           : 3,
    'wolves_per_swarm'   : 5,
    'camgwo_iters'       : 10,
    'exchange_every'     : 5,
    'obl_every'          : 5,
    'obl_rate'           : 0.3,

    # Stage 3 — SHAP pruning
    'shap_percentile'    : 15,    # remove bottom 15% by SHAP
    'shap_sample'        : 300,   # samples for SHAP computation

    # RF fitness — fast approximate
    'fitness_n_trees'    : 10,
    'fitness_max_depth'  : 6,
    'fitness_cv_folds'   : 3,

    # RF evaluation — full
    'eval_n_trees'       : 100,

    'alpha'              : 0.9,
    'n_runs'             : 3,
    'random_seed_base'   : 42,
    'output_dir'         : 'results_safe_test',
}


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_preprocess(csv_path, label_col='active'):
    print(f"  Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    y  = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col])
    df = df.select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df)*0.8))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    X  = MinMaxScaler().fit_transform(df.values)
    print(f"    {X.shape[0]} compounds | {X.shape[1]} features")
    print(f"    Classes: {np.bincount(y)} (pos={np.mean(y)*100:.1f}%)")
    return X, y, list(df.columns)


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 0 — INTELLIGENT PRE-FILTERING
# ─────────────────────────────────────────────────────────────────────────────

def prefilter(X, y, cfg):
    """
    Reduce features from ~1328 to ~250-300 before metaheuristic search.
    Steps: variance filter → correlation filter → top MI filter
    """
    print(f"\n  [Stage 0] Pre-filtering {X.shape[1]} features...")
    t = time.time()
    d = X.shape[1]

    # Step 1: Variance filter
    var      = X.var(axis=0)
    var_keep = var > cfg['var_threshold']
    X_v      = X[:, var_keep]
    print(f"    After variance filter: {X_v.shape[1]}")

    # Step 2: MI scores on variance-filtered features
    mi = mutual_info_classif(X_v, y, random_state=42)

    # Step 3: Correlation filter — remove redundant features
    # For each correlated pair, keep the one with higher MI
    corr  = np.corrcoef(X_v.T)
    keep  = np.ones(X_v.shape[1], dtype=bool)
    order = np.argsort(mi)[::-1]  # process high-MI first
    for i_pos, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[i_pos+1:]:
            if not keep[j]:
                continue
            if abs(corr[i, j]) > cfg['corr_threshold']:
                keep[j] = False  # keep i (higher MI), remove j

    X_c = X_v[:, keep]
    print(f"    After correlation filter: {X_c.shape[1]}")

    # Step 4: Top MI features
    mi2   = mutual_info_classif(X_c, y, random_state=42)
    k     = max(50, int(cfg['prefilter_top_pct'] * X_c.shape[1]))
    top_k = np.argsort(mi2)[::-1][:k]
    X_pre = X_c[:, top_k]
    mi_pre = mi2[top_k]
    mi_pre_norm = mi_pre / (mi_pre.max() + 1e-8)

    # Build index mapping back to original features
    var_idx  = np.where(var_keep)[0]
    corr_idx = var_idx[keep]
    pre_idx  = corr_idx[top_k]

    print(f"    After MI filter (top {cfg['prefilter_top_pct']*100:.0f}%): {X_pre.shape[1]}")
    print(f"    Pre-filter time: {time.time()-t:.1f}s")

    return X_pre, pre_idx, mi_pre_norm


# ─────────────────────────────────────────────────────────────────────────────
# RF-FAST FITNESS FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def fitness_rf(mask, X, y, cfg):
    """
    Fast RF-AUC fitness — directly optimises what we measure.
    10 trees, 3-fold CV, all cores.
    """
    if np.sum(mask) == 0:
        return 1.0
    X_sel = X[:, mask == 1]
    rf    = RandomForestClassifier(
        n_estimators = cfg['fitness_n_trees'],
        max_depth    = cfg['fitness_max_depth'],
        n_jobs       = -1,
        random_state = np.random.randint(10000)
    )
    cv  = StratifiedKFold(
        n_splits     = cfg['fitness_cv_folds'],
        shuffle      = True,
        random_state = np.random.randint(10000)
    )
    auc = np.mean(cross_val_score(rf, X_sel, y, cv=cv,
                                   scoring='roc_auc'))
    return (cfg['alpha'] * (1 - auc) +
            (1 - cfg['alpha']) * (np.sum(mask) / len(mask)))


def binarize(position):
    """V-shaped transfer function."""
    t = np.abs(np.tanh(position - 0.5))
    return (np.random.rand(len(position)) < t).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — THDOA WITH RF FITNESS
# ─────────────────────────────────────────────────────────────────────────────

def sine_chaotic_init(n_agents, d, mi_scores=None):
    """MI-guided sine chaotic initialisation."""
    agents = np.zeros((n_agents, d))
    x = np.random.rand()
    for i in range(n_agents):
        seq = np.zeros(d)
        for j in range(d):
            x = np.abs(np.sin(np.pi * x))
            seq[j] = x
        if mi_scores is not None:
            agents[i] = seq * (0.3 + 0.7 * mi_scores)
        else:
            agents[i] = seq
    return np.clip(agents, 0, 1)


def thdoa_space_reduction(agents, mi_scores):
    binary = np.array([binarize(a) for a in agents])
    freq   = np.mean(binary, axis=0)
    comb   = 0.5 * freq / (freq.max()+1e-8) + 0.5 * mi_scores
    agents[:, comb < np.percentile(comb, 20)] *= 0.5
    return agents


def stage1_thdoa(X, y, mi_scores, cfg):
    d        = X.shape[1]
    agents   = sine_chaotic_init(cfg['thdoa_agents'], d, mi_scores)
    fits     = np.array([fitness_rf(binarize(a), X, y, cfg)
                         for a in agents])
    best_a   = agents[np.argmin(fits)].copy()
    best_f   = fits.min()
    conv     = []
    r        = cfg['thdoa_r']

    for t in range(cfg['thdoa_iters']):
        new_a = agents.copy()
        for i in range(cfg['thdoa_agents']):
            nb    = np.random.choice(
                [j for j in range(cfg['thdoa_agents']) if j!=i],
                3, replace=False)
            new_a[i] = np.clip(
                agents[i] + r*(agents[nb].mean(0)-agents[i]), 0, 1)
        r *= cfg['thdoa_cooling']

        new_f = np.array([fitness_rf(binarize(a), X, y, cfg)
                          for a in new_a])
        better = new_f < fits
        agents[better] = new_a[better]
        fits[better]   = new_f[better]

        if fits.min() < best_f:
            best_a = agents[fits.argmin()].copy()
            best_f = fits.min()

        conv.append(float(best_f))

        if (t+1) % cfg['thdoa_prune_every'] == 0:
            agents = thdoa_space_reduction(agents, mi_scores)

        if (t+1) % 10 == 0:
            print(f"    THDOA {t+1}/{cfg['thdoa_iters']} "
                  f"fit={best_f:.4f} feat={binarize(best_a).sum()}")

    return best_a, best_f, conv


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2 — MULTI-SWARM CAMGWO WITH RF FITNESS
# ─────────────────────────────────────────────────────────────────────────────

def gwo_update(wolf, aw, bw, dw, a_coef):
    new = np.zeros(len(wolf))
    for ldr in [aw, bw, dw]:
        r1 = np.random.rand(len(wolf))
        r2 = np.random.rand(len(wolf))
        A  = 2*a_coef*r1 - a_coef
        C  = 2*r2
        new += ldr - A*np.abs(C*ldr - wolf)
    return np.clip(new/3, 0, 1)


def update_swarm(wolves, X, y, a_coef, cfg):
    fits = np.array([fitness_rf(binarize(w), X, y, cfg) for w in wolves])
    idx  = np.argsort(fits)
    new  = np.array([gwo_update(w, wolves[idx[0]], wolves[idx[1]],
                                wolves[idx[2]], a_coef)
                     for w in wolves])
    return new, wolves[idx[0]].copy(), fits[idx[0]]


def quasi_obl(wolves, X, y, cfg):
    fits = np.array([fitness_rf(binarize(w), X, y, cfg) for w in wolves])
    worst = np.argsort(fits)[::-1][:max(1, int(len(wolves)*cfg['obl_rate']))]
    new   = wolves.copy()
    for i in worst:
        cand = np.clip(wolves[i]+np.random.rand(len(wolves[i]))*(
               1-2*wolves[i]), 0, 1)
        if fitness_rf(binarize(cand), X, y, cfg) < fits[i]:
            new[i] = cand
    return new


def stage2_camgwo(X, y, warm, mi_scores, cfg):
    d  = X.shape[1]
    wp = cfg['wolves_per_swarm']

    s0 = np.clip(np.tile(warm,(wp,1)) + np.random.normal(0,.05,(wp,d)), 0, 1)
    s1 = sine_chaotic_init(wp, d, mi_scores)
    s2 = np.clip(np.tile(1-warm,(wp,1)) + np.random.normal(0,.05,(wp,d)), 0, 1)
    swarms = [s0, s1, s2]

    gbest = warm.copy()
    gfit  = fitness_rf(binarize(warm), X, y, cfg)
    conv  = []

    for t in range(cfg['camgwo_iters']):
        a_c     = 2*np.cos(np.pi*t/(2*cfg['camgwo_iters']))
        s_bests = []

        for s in range(cfg['n_swarms']):
            swarms[s], ab, af = update_swarm(swarms[s], X, y, a_c, cfg)
            s_bests.append(ab.copy())
            if af < gfit:
                gbest = ab.copy()
                gfit  = af

        if (t+1) % cfg['obl_every'] == 0:
            for s in range(cfg['n_swarms']):
                swarms[s] = quasi_obl(swarms[s], X, y, cfg)

        if (t+1) % cfg['exchange_every'] == 0:
            for s in range(cfg['n_swarms']):
                fits    = np.array([fitness_rf(binarize(w), X, y, cfg)
                                    for w in swarms[s]])
                worst_i = np.argmax(fits)
                swarms[s][worst_i] = s_bests[(s+1)%cfg['n_swarms']].copy()

        conv.append(float(gfit))

        if (t+1) % 10 == 0:
            print(f"    CAMGWO {t+1}/{cfg['camgwo_iters']} "
                  f"fit={gfit:.4f} feat={binarize(gbest).sum()}")

    return gbest, gfit, conv


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3 — SHAP-BASED PRUNING
# ─────────────────────────────────────────────────────────────────────────────

def stage3_shap_prune(mask, X, y, cfg):
    """
    Remove features with near-zero SHAP contribution.
    More principled than greedy backward elimination.
    """
    if np.sum(mask) <= 5:
        return mask

    X_sel = X[:, mask == 1]
    rf    = RandomForestClassifier(
        n_estimators=50, n_jobs=-1, random_state=42)
    rf.fit(X_sel, y)

    # SHAP values on a sample
    sample_n  = min(cfg['shap_sample'], len(X_sel))
    idx_s     = np.random.choice(len(X_sel), sample_n, replace=False)
    explainer = shap.TreeExplainer(rf)
    sv        = explainer.shap_values(X_sel[idx_s])

    # Handle both API versions
    if isinstance(sv, list):
        sv = sv[1]
    elif hasattr(sv, '__len__') and len(np.array(sv).shape) == 3:
        sv = np.array(sv)[:, :, 1]

    mean_shap = np.abs(sv).mean(axis=0)
    threshold = np.percentile(mean_shap, cfg['shap_percentile'])
    keep      = mean_shap > threshold

    new_mask  = mask.copy()
    sel_idx   = np.where(mask == 1)[0]
    for i, k in enumerate(keep):
        if not k:
            new_mask[sel_idx[i]] = 0

    if np.sum(new_mask) < 10:
        return mask  # safety: don't prune too aggressively

    print(f"    SHAP pruning: {np.sum(mask)} → {np.sum(new_mask)} features")
    return new_mask


# ─────────────────────────────────────────────────────────────────────────────
# FULL EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_full(mask, X, y, feature_names_pre, orig_idx,
                  all_feat_names, run_id, cfg):
    """Full RF + SMOTE evaluation with all metrics."""
    X_sel = X[:, mask == 1]
    sel_i = np.where(mask == 1)[0]
    sel_n = [all_feat_names[orig_idx[i]] for i in sel_i
             if i < len(orig_idx)]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y, test_size=0.2, stratify=y,
        random_state=cfg['random_seed_base'] + run_id)

    try:
        k  = min(5, np.bincount(y_tr).min()-1)
        sm = SMOTE(random_state=cfg['random_seed_base']+run_id,
                   k_neighbors=k)
        X_b, y_b = sm.fit_resample(X_tr, y_tr)
    except Exception:
        X_b, y_b = X_tr, y_tr

    rf = RandomForestClassifier(
        n_estimators=cfg['eval_n_trees'],
        n_jobs=-1, random_state=42)
    rf.fit(X_b, y_b)

    y_pred = rf.predict(X_te)
    y_prob = rf.predict_proba(X_te)[:, 1]

    try:
        tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()
        sens = float(tp/(tp+fn+1e-10))
        spec = float(tn/(tn+fp+1e-10))
    except Exception:
        sens = spec = None

    try:
        auc = float(roc_auc_score(y_te, y_prob))
    except Exception:
        auc = None

    return {
        'accuracy'   : round(float(np.mean(y_pred==y_te)), 4),
        'auc'        : round(auc, 4) if auc else None,
        'sensitivity': round(sens, 4) if sens else None,
        'specificity': round(spec, 4) if spec else None,
        'precision'  : round(float(precision_score(
                            y_te, y_pred, zero_division=0)), 4),
        'f1'         : round(float(f1_score(
                            y_te, y_pred, zero_division=0)), 4),
        'mcc'        : round(float(matthews_corrcoef(y_te, y_pred)), 4),
        'n_features' : int(np.sum(mask)),
        'sel_names'  : sel_n,
    }


def fmt(v):
    return f"{v:.4f}" if v is not None else "N/A"


# ─────────────────────────────────────────────────────────────────────────────
# ONE COMPLETE RUN
# ─────────────────────────────────────────────────────────────────────────────

def run_once(X_pre, y, orig_idx, all_feat_names,
             mi_scores, run_id, cfg):
    np.random.seed(cfg['random_seed_base'] + run_id)
    d       = X_pre.shape[1]
    t_start = time.time()

    print(f"\n  ── Run {run_id+1}/{cfg['n_runs']} ──────────────────────")

    # Stage 1
    print(f"  [Stage 1] THDOA RF ({cfg['thdoa_agents']} agents, "
          f"{cfg['thdoa_iters']} iters)...")
    t1 = time.time()
    warm, f1_val, conv1 = stage1_thdoa(X_pre, y, mi_scores, cfg)
    print(f"  ✓ Stage 1: fit={f1_val:.4f} "
          f"feat={binarize(warm).sum()} "
          f"time={time.time()-t1:.0f}s")

    # Stage 2
    print(f"  [Stage 2] CAMGWO RF ({cfg['n_swarms']}×"
          f"{cfg['wolves_per_swarm']}, "
          f"{cfg['camgwo_iters']} iters)...")
    t2 = time.time()
    best, f2_val, conv2 = stage2_camgwo(
        X_pre, y, warm, mi_scores, cfg)
    raw_mask = binarize(best)
    impr = (f1_val-f2_val)/(f1_val+1e-10)*100
    print(f"  ✓ Stage 2: fit={f2_val:.4f} "
          f"feat={raw_mask.sum()} "
          f"S1→S2={impr:.1f}% "
          f"time={time.time()-t2:.0f}s")

    # Stage 3 — SHAP pruning
    print(f"  [Stage 3] SHAP pruning...")
    t3 = time.time()
    final_mask = stage3_shap_prune(raw_mask, X_pre, y, cfg)
    print(f"  ✓ Stage 3: {final_mask.sum()} features "
          f"time={time.time()-t3:.0f}s")

    # Full evaluation
    metrics = evaluate_full(
        final_mask, X_pre, y,
        None, orig_idx, all_feat_names, run_id, cfg)

    total = time.time() - t_start
    print(f"\n  ┌──────────────────────────────────────────┐")
    print(f"  │  RUN {run_id+1} RESULTS                          │")
    print(f"  ├──────────────────────────────────────────┤")
    print(f"  │  Features : {metrics['n_features']:>4} / {d:<4}             │")
    print(f"  │  Accuracy : {fmt(metrics['accuracy'])}                   │")
    print(f"  │  AUC      : {fmt(metrics['auc'])}                   │")
    print(f"  │  F1       : {fmt(metrics['f1'])}                   │")
    print(f"  │  MCC      : {fmt(metrics['mcc'])}                   │")
    print(f"  │  Time     : {total:>6.0f}s                   │")
    print(f"  └──────────────────────────────────────────┘")

    return {
        'run_id'         : run_id,
        'n_features'     : metrics['n_features'],
        'n_search_space' : d,
        'feature_reduction': round(1 - metrics['n_features']/d, 4),
        'accuracy'       : metrics['accuracy'],
        'auc'            : metrics['auc'],
        'sensitivity'    : metrics['sensitivity'],
        'specificity'    : metrics['specificity'],
        'precision'      : metrics['precision'],
        'f1'             : metrics['f1'],
        'mcc'            : metrics['mcc'],
        'selected_features': metrics['sel_names'],
        'thdoa_conv'     : conv1,
        'camgwo_conv'    : conv2,
        's2_improvement' : round(impr, 2),
        'total_time_s'   : round(total, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# DATASET RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_dataset(name, csv_path, cfg):
    print(f"\n{'='*60}")
    print(f"  DATASET: {name}")
    print(f"{'='*60}")

    X, y, feat_names = load_and_preprocess(csv_path)
    os.makedirs(cfg['output_dir'], exist_ok=True)

    # Pre-filter
    X_pre, orig_idx, mi_scores = prefilter(X, y, cfg)
    d_orig = X.shape[1]
    d_pre  = X_pre.shape[1]

    all_results = []
    freq        = {}

    for run_id in range(cfg['n_runs']):
        r = run_once(X_pre, y, orig_idx, feat_names,
                     mi_scores, run_id, cfg)
        all_results.append(r)

        for fn in r['selected_features']:
            freq[fn] = freq.get(fn, 0) + 1

        ckpt = os.path.join(cfg['output_dir'],
                             f"{name.lower()}_checkpoint.json")
        with open(ckpt, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"  [Checkpoint — run {run_id+1}/{cfg['n_runs']}]")

    # Aggregate
    def agg(k):
        v = [r[k] for r in all_results if r.get(k) is not None]
        if not v: return None, None, None
        return round(np.mean(v),4), round(np.std(v),4), round(np.max(v),4)

    acc_m, acc_s, acc_b   = agg('accuracy')
    auc_m, auc_s, auc_b   = agg('auc')
    f1_m,  f1_s,  f1_b    = agg('f1')
    mcc_m, mcc_s, mcc_b   = agg('mcc')
    sens_m,sens_s,sens_b  = agg('sensitivity')
    spec_m,spec_s,spec_b  = agg('specificity')
    prec_m,prec_s,prec_b  = agg('precision')
    nf     = [r['n_features'] for r in all_results]

    top_feats = sorted(freq.items(), key=lambda x:x[1], reverse=True)[:20]

    summary = {
        'dataset'            : name,
        'n_compounds'        : X.shape[0],
        'n_features_original': d_orig,
        'n_features_search'  : d_pre,
        'n_runs'             : cfg['n_runs'],
        'acc_mean' :acc_m, 'acc_std' :acc_s, 'acc_best' :acc_b,
        'auc_mean' :auc_m, 'auc_std' :auc_s, 'auc_best' :auc_b,
        'f1_mean'  :f1_m,  'f1_std'  :f1_s,  'f1_best'  :f1_b,
        'mcc_mean' :mcc_m, 'mcc_std' :mcc_s, 'mcc_best' :mcc_b,
        'sens_mean':sens_m,'sens_std':sens_s,'sens_best':sens_b,
        'spec_mean':spec_m,'spec_std':spec_s,'spec_best':spec_b,
        'prec_mean':prec_m,'prec_std':prec_s,'prec_best':prec_b,
        'feat_mean': round(np.mean(nf),2),
        'feat_std' : round(np.std(nf),2),
        'feat_min' : int(np.min(nf)),
        'feat_max' : int(np.max(nf)),
        'reduction_from_original': round((1-np.mean(nf)/d_orig)*100,2),
        'reduction_from_search'  : round((1-np.mean(nf)/d_pre)*100,2),
        'top_features': top_feats,
        'runs'        : all_results,
    }

    # Print summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY — {name} ({cfg['n_runs']} runs, RF fitness + SHAP)")
    print(f"{'='*60}")
    print(f"  {'Metric':<14} {'Mean':>8} {'Std':>8} {'Best':>8}")
    print(f"  {'-'*42}")
    for metric, m, s, b in [
        ('Accuracy',    acc_m, acc_s, acc_b),
        ('AUC',         auc_m, auc_s, auc_b),
        ('Sensitivity', sens_m,sens_s,sens_b),
        ('Specificity', spec_m,spec_s,spec_b),
        ('Precision',   prec_m,prec_s,prec_b),
        ('F1',          f1_m,  f1_s,  f1_b),
        ('MCC',         mcc_m, mcc_s, mcc_b),
    ]:
        print(f"  {metric:<14} {fmt(m):>8} {fmt(s):>8} {fmt(b):>8}")

    print(f"\n  Features: {summary['feat_mean']:.1f} ± {summary['feat_std']:.1f} "
          f"/ {d_orig} ({summary['reduction_from_original']:.1f}% reduction)")
    print(f"\n  Top features:")
    for fn, cnt in top_feats[:10]:
        print(f"    {'█'*cnt}{'░'*(cfg['n_runs']-cnt)} {fn} ({cnt}/{cfg['n_runs']})")

    out = os.path.join(cfg['output_dir'], f"{name.lower()}_results.json")
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved: {out}")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    print("\n" + "="*60)
    print("  SAFE-FS: Synergistic Adaptive Feature Elimination")
    print("  RF-AUC fitness | Pre-filtering | SHAP pruning")
    print(f"  Runs={CONFIG['n_runs']} | "
          f"THDOA={CONFIG['thdoa_iters']}iters | "
          f"CAMGWO={CONFIG['camgwo_iters']}iters")
    print(f"  Wolves: {CONFIG['n_swarms']}×{CONFIG['wolves_per_swarm']}"
          f"={CONFIG['n_swarms']*CONFIG['wolves_per_swarm']}")
    print(f"  Expected: beats No Selection on all metrics")
    print("="*60)

    summaries = {}

    if Path(CONFIG['b3db_path']).exists():
        summaries['B3DB'] = run_dataset(
            'B3DB', CONFIG['b3db_path'], CONFIG)

    # Ames commented out for quick test
    # if Path(CONFIG['ames_path']).exists():
    #     summaries['Ames'] = run_dataset(
    #         'Ames', CONFIG['ames_path'], CONFIG)

    total = time.time() - t_start
    if summaries:
        print(f"\n\n{'='*60}")
        print("  FINAL RESULTS — SAFE-FS")
        print(f"{'='*60}")
        print(f"  {'Dataset':<8} {'Acc':>8} {'AUC':>8} "
              f"{'F1':>8} {'MCC':>8} {'Feats':>7}")
        print(f"  {'-'*52}")
        for ds, s in summaries.items():
            print(f"  {ds:<8} "
                  f"{fmt(s.get('acc_mean')):>8} "
                  f"{fmt(s.get('auc_mean')):>8} "
                  f"{fmt(s.get('f1_mean')):>8} "
                  f"{fmt(s.get('mcc_mean')):>8} "
                  f"{s.get('feat_mean',0):>7.1f}")

        print(f"\n  Baseline (No Selection): Acc=0.896, AUC=0.963")
        print(f"  LDA-RASAR (published):   Acc=0.781, AUC=0.840")
        print(f"\n  Total: {total/3600:.1f}h | {CONFIG['output_dir']}/")


if __name__ == '__main__':
    main()