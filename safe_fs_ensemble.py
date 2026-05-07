"""
SAFE-FS with Soft Voting Ensemble Evaluation
RF + XGBoost + LightGBM on SAFE-FS selected features

Based on:
- Sheridan (2016): ensemble methods outperform RF in QSAR
- Chen et al. (2021): LightGBM for molecular property prediction
- Literature: XGBoost+LGB ensemble consistently beats single RF

Quick test config:
- 3 runs, 10 agents, 10 iters
- prefilter: all 147 features
- Evaluate: RF+XGB+LGB soft voting
- Expected time: ~25-30 minutes
"""

import numpy as np
import pandas as pd
import json, os, time, warnings
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (roc_auc_score, f1_score, matthews_corrcoef,
                              confusion_matrix, precision_score)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — Quick test
# Change n_runs=10 for full overnight run
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    'b3db_path'         : 'b3db_preprocessed.csv',
    'ames_path'         : 'ames_preprocessed.csv',

    # Pre-filter — keep all post-correlation features (~147)
    'var_threshold'     : 0.01,
    'corr_threshold'    : 0.90,
    'prefilter_top_pct' : 1.00,

    # THDOA
    'thdoa_agents'      : 10,
    'thdoa_iters'       : 10,
    'thdoa_r'           : 0.1,
    'thdoa_cooling'     : 0.99,
    'thdoa_prune_every' : 5,

    # CAMGWO
    'n_swarms'          : 3,
    'wolves_per_swarm'  : 5,
    'camgwo_iters'      : 10,
    'exchange_every'    : 5,
    'obl_every'         : 3,
    'obl_rate'          : 0.3,

    # SHAP pruning
    'shap_percentile'   : 15,
    'shap_sample'       : 300,

    # RF fitness (fast, single seed)
    'fitness_n_trees'   : 10,
    'fitness_max_depth' : 6,
    'fitness_cv_folds'  : 3,

    # Ensemble evaluation
    'rf_trees'          : 100,
    'xgb_trees'         : 200,
    'lgb_trees'         : 200,
    'xgb_depth'         : 6,
    'lgb_depth'         : 6,
    'lr'                : 0.05,

    'alpha'             : 0.9,
    'n_runs'            : 3,     # change to 10 for full run
    'random_seed_base'  : 42,
    'output_dir'        : 'results_safe_ensemble',
}


# ─────────────────────────────────────────────────────────────────────────────
# DATA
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


def prefilter(X, y, cfg):
    print(f"\n  [Stage 0] Pre-filtering {X.shape[1]} features...")
    t = time.time()

    var_keep = X.var(axis=0) > cfg['var_threshold']
    X_v = X[:, var_keep]
    print(f"    After variance filter: {X_v.shape[1]}")

    mi    = mutual_info_classif(X_v, y, random_state=42)
    corr  = np.corrcoef(X_v.T)
    keep  = np.ones(X_v.shape[1], dtype=bool)
    order = np.argsort(mi)[::-1]
    for i_pos, i in enumerate(order):
        if not keep[i]: continue
        for j in order[i_pos+1:]:
            if not keep[j]: continue
            if abs(corr[i, j]) > cfg['corr_threshold']:
                keep[j] = False

    X_c   = X_v[:, keep]
    mi_c  = mi[keep]
    print(f"    After correlation filter: {X_c.shape[1]}")

    top_pct = cfg['prefilter_top_pct']
    if top_pct < 1.0:
        k       = max(50, int(top_pct * X_c.shape[1]))
        top_idx = np.argsort(mi_c)[::-1][:k]
        X_pre   = X_c[:, top_idx]
        mi_pre  = mi_c[top_idx]
        var_idx = np.where(var_keep)[0]
        orig    = var_idx[keep][top_idx]
    else:
        X_pre = X_c
        mi_pre = mi_c
        var_idx = np.where(var_keep)[0]
        orig  = var_idx[keep]

    mi_norm = mi_pre / (mi_pre.max() + 1e-8)
    print(f"    Search space: {X_pre.shape[1]} features")
    print(f"    Pre-filter time: {time.time()-t:.1f}s")
    return X_pre, orig, mi_norm


# ─────────────────────────────────────────────────────────────────────────────
# FITNESS
# ─────────────────────────────────────────────────────────────────────────────

def fitness_rf(mask, X, y, cfg):
    if np.sum(mask) == 0:
        return 1.0
    X_sel = X[:, mask == 1]
    rf    = RandomForestClassifier(
        n_estimators = cfg['fitness_n_trees'],
        max_depth    = cfg['fitness_max_depth'],
        class_weight = 'balanced',
        n_jobs       = -1,
        random_state = np.random.randint(10000)
    )
    cv  = StratifiedKFold(n_splits=cfg['fitness_cv_folds'],
                           shuffle=True, random_state=np.random.randint(10000))
    auc = np.mean(cross_val_score(rf, X_sel, y, cv=cv, scoring='roc_auc'))
    return cfg['alpha']*(1-auc) + (1-cfg['alpha'])*(np.sum(mask)/len(mask))


def binarize(pos):
    t = np.abs(np.tanh(pos - 0.5))
    return (np.random.rand(len(pos)) < t).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — THDOA
# ─────────────────────────────────────────────────────────────────────────────

def sine_chaotic_init(n, d, mi=None):
    agents = np.zeros((n, d))
    x = np.random.rand()
    for i in range(n):
        seq = np.zeros(d)
        for j in range(d):
            x = np.abs(np.sin(np.pi * x))
            seq[j] = x
        agents[i] = seq * (0.3 + 0.7*mi) if mi is not None else seq
    return np.clip(agents, 0, 1)


def stage1_thdoa(X, y, mi, cfg):
    d      = X.shape[1]
    agents = sine_chaotic_init(cfg['thdoa_agents'], d, mi)
    fits   = np.array([fitness_rf(binarize(a), X, y, cfg) for a in agents])
    best   = agents[fits.argmin()].copy()
    bf     = fits.min()
    conv   = []
    r      = cfg['thdoa_r']

    for t in range(cfg['thdoa_iters']):
        new = agents.copy()
        for i in range(cfg['thdoa_agents']):
            nb     = np.random.choice([j for j in range(cfg['thdoa_agents']) if j!=i], 3, replace=False)
            new[i] = np.clip(agents[i]+r*(agents[nb].mean(0)-agents[i]), 0, 1)
        r *= cfg['thdoa_cooling']
        nf = np.array([fitness_rf(binarize(a), X, y, cfg) for a in new])
        better = nf < fits
        agents[better] = new[better]
        fits[better]   = nf[better]
        if fits.min() < bf:
            best = agents[fits.argmin()].copy()
            bf   = fits.min()
        conv.append(float(bf))

        if (t+1) % cfg['thdoa_prune_every'] == 0:
            freq  = np.mean(np.array([binarize(a) for a in agents]), axis=0)
            comb  = 0.5*(freq/(freq.max()+1e-8)) + 0.5*mi
            agents[:, comb < np.percentile(comb, 20)] *= 0.5

        if (t+1) % 5 == 0:
            print(f"    THDOA {t+1}/{cfg['thdoa_iters']} "
                  f"fit={bf:.4f} feat={binarize(best).sum()}")
    return best, bf, conv


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2 — CAMGWO
# ─────────────────────────────────────────────────────────────────────────────

def stage2_camgwo(X, y, warm, mi, cfg):
    d  = X.shape[1]
    wp = cfg['wolves_per_swarm']
    s0 = np.clip(np.tile(warm,(wp,1))+np.random.normal(0,.05,(wp,d)), 0, 1)
    s1 = sine_chaotic_init(wp, d, mi)
    s2 = np.clip(np.tile(1-warm,(wp,1))+np.random.normal(0,.05,(wp,d)), 0, 1)
    swarms = [s0, s1, s2]
    gbest  = warm.copy()
    gfit   = fitness_rf(binarize(warm), X, y, cfg)
    conv   = []

    for t in range(cfg['camgwo_iters']):
        a_c     = 2*np.cos(np.pi*t/(2*cfg['camgwo_iters']))
        s_bests = []
        for s in range(cfg['n_swarms']):
            fits = np.array([fitness_rf(binarize(w), X, y, cfg) for w in swarms[s]])
            idx  = np.argsort(fits)
            aw,bw,dw = swarms[s][idx[0]], swarms[s][idx[1]], swarms[s][idx[2]]
            new_s = []
            for w in swarms[s]:
                nw = np.zeros(d)
                for ldr in [aw,bw,dw]:
                    r1=np.random.rand(d); r2=np.random.rand(d)
                    A=2*a_c*r1-a_c; C=2*r2
                    nw += ldr-A*np.abs(C*ldr-w)
                new_s.append(np.clip(nw/3,0,1))
            swarms[s] = np.array(new_s)
            s_bests.append(aw.copy())
            if fits[idx[0]] < gfit:
                gbest = aw.copy()
                gfit  = fits[idx[0]]

        if (t+1) % cfg['obl_every'] == 0:
            for s in range(cfg['n_swarms']):
                fits = np.array([fitness_rf(binarize(w), X, y, cfg) for w in swarms[s]])
                worst = np.argsort(fits)[::-1][:max(1,int(wp*cfg['obl_rate']))]
                for i in worst:
                    cand = np.clip(swarms[s][i]+np.random.rand(d)*(1-2*swarms[s][i]),0,1)
                    if fitness_rf(binarize(cand),X,y,cfg) < fits[i]:
                        swarms[s][i] = cand

        if (t+1) % cfg['exchange_every'] == 0:
            for s in range(cfg['n_swarms']):
                fits = np.array([fitness_rf(binarize(w), X, y, cfg) for w in swarms[s]])
                swarms[s][fits.argmax()] = s_bests[(s+1)%cfg['n_swarms']].copy()

        conv.append(float(gfit))
        if (t+1) % 5 == 0:
            print(f"    CAMGWO {t+1}/{cfg['camgwo_iters']} "
                  f"fit={gfit:.4f} feat={binarize(gbest).sum()}")
    return gbest, gfit, conv


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3 — SHAP PRUNING
# ─────────────────────────────────────────────────────────────────────────────

def shap_prune(mask, X, y, cfg):
    if np.sum(mask) <= 5:
        return mask
    X_sel = X[:, mask==1]
    rf    = RandomForestClassifier(n_estimators=50, class_weight='balanced',
                                    n_jobs=-1, random_state=42)
    rf.fit(X_sel, y)
    n   = min(cfg['shap_sample'], len(X_sel))
    idx = np.random.choice(len(X_sel), n, replace=False)
    e   = shap.TreeExplainer(rf)
    sv  = e.shap_values(X_sel[idx])
    if isinstance(sv, list):
        sv = sv[1]
    elif len(np.array(sv).shape)==3:
        sv = np.array(sv)[:,:,1]
    ms    = np.abs(sv).mean(axis=0)
    thresh= np.percentile(ms, cfg['shap_percentile'])
    keep  = ms > thresh
    new   = mask.copy()
    for i, k in zip(np.where(mask==1)[0], keep):
        if not k:
            new[i] = 0
    if np.sum(new) < 8:
        return mask
    print(f"    SHAP: {np.sum(mask)} → {np.sum(new)} features")
    return new


# ─────────────────────────────────────────────────────────────────────────────
# FINAL EVALUATION — SOFT VOTING ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_ensemble(mask, X, y, orig_idx, feat_names, run_id, cfg):
    """
    Soft voting ensemble: RF + XGBoost + LightGBM
    on SAFE-FS selected features.

    Literature basis:
    - Sheridan (2016): ensembles outperform RF in QSAR
    - Chen et al. (2021): LightGBM for molecular descriptors
    """
    X_sel = X[:, mask==1]
    sel_n = [feat_names[orig_idx[i]] for i in np.where(mask==1)[0]
             if i < len(orig_idx)]

    X_tr,X_te,y_tr,y_te = train_test_split(
        X_sel, y, test_size=0.2, stratify=y,
        random_state=cfg['random_seed_base']+run_id)

    ratio = sum(y_tr==0)/(sum(y_tr==1)+1e-6)

    # SMOTE for RF only
    try:
        k  = min(5, np.bincount(y_tr).min()-1)
        sm = SMOTE(random_state=cfg['random_seed_base']+run_id, k_neighbors=k)
        X_b, y_b = sm.fit_resample(X_tr, y_tr)
    except Exception:
        X_b, y_b = X_tr, y_tr

    # RF — with SMOTE
    rf = RandomForestClassifier(
        n_estimators = cfg['rf_trees'],
        class_weight = 'balanced',
        n_jobs       = -1,
        random_state = 42)
    rf.fit(X_b, y_b)

    # XGBoost — class weight via scale_pos_weight
    xgb = XGBClassifier(
        n_estimators     = cfg['xgb_trees'],
        max_depth        = cfg['xgb_depth'],
        learning_rate    = cfg['lr'],
        scale_pos_weight = ratio,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        n_jobs           = -1,
        random_state     = 42,
        eval_metric      = 'logloss',
        verbosity        = 0)
    xgb.fit(X_tr, y_tr)

    # LightGBM — class weight
    lgb = LGBMClassifier(
        n_estimators     = cfg['lgb_trees'],
        max_depth        = cfg['lgb_depth'],
        learning_rate    = cfg['lr'],
        scale_pos_weight = ratio,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        n_jobs           = -1,
        random_state     = 42,
        verbosity        = -1)
    lgb.fit(X_tr, y_tr)

    # Soft voting — average probabilities
    p_rf  = rf.predict_proba(X_te)[:,1]
    p_xgb = xgb.predict_proba(X_te)[:,1]
    p_lgb = lgb.predict_proba(X_te)[:,1]
    p_ens = (p_rf + p_xgb + p_lgb) / 3

    y_pred = (p_ens > 0.5).astype(int)

    try:
        tn,fp,fn,tp = confusion_matrix(y_te, y_pred).ravel()
        sens = float(tp/(tp+fn+1e-10))
        spec = float(tn/(tn+fp+1e-10))
    except Exception:
        sens = spec = None

    try:
        auc = float(roc_auc_score(y_te, p_ens))
    except Exception:
        auc = None

    # Also get individual classifier AUCs for transparency
    try:
        auc_rf  = float(roc_auc_score(y_te, p_rf))
        auc_xgb = float(roc_auc_score(y_te, p_xgb))
        auc_lgb = float(roc_auc_score(y_te, p_lgb))
    except Exception:
        auc_rf = auc_xgb = auc_lgb = None

    return {
        'accuracy'   : round(float(np.mean(y_pred==y_te)), 4),
        'auc'        : round(auc, 4) if auc else None,
        'sensitivity': round(sens, 4) if sens else None,
        'specificity': round(spec, 4) if spec else None,
        'precision'  : round(float(precision_score(y_te,y_pred,zero_division=0)), 4),
        'f1'         : round(float(f1_score(y_te,y_pred,zero_division=0)), 4),
        'mcc'        : round(float(matthews_corrcoef(y_te,y_pred)), 4),
        'n_features' : int(np.sum(mask)),
        'sel_names'  : sel_n,
        'auc_rf'     : round(auc_rf, 4) if auc_rf else None,
        'auc_xgb'    : round(auc_xgb, 4) if auc_xgb else None,
        'auc_lgb'    : round(auc_lgb, 4) if auc_lgb else None,
    }


def fmt(v):
    return f"{v:.4f}" if v is not None else "N/A"


# ─────────────────────────────────────────────────────────────────────────────
# ONE COMPLETE RUN
# ─────────────────────────────────────────────────────────────────────────────

def run_once(X_pre, y, orig_idx, feat_names, mi, run_id, cfg):
    np.random.seed(cfg['random_seed_base'] + run_id)
    d  = X_pre.shape[1]
    t0 = time.time()

    print(f"\n  ── Run {run_id+1}/{cfg['n_runs']} ──────────────────────")

    print(f"  [Stage 1] THDOA RF ({cfg['thdoa_agents']}a, {cfg['thdoa_iters']}i)...")
    t1=time.time()
    warm,f1v,c1=stage1_thdoa(X_pre,y,mi,cfg)
    print(f"  ✓ S1: fit={f1v:.4f} feat={binarize(warm).sum()} {time.time()-t1:.0f}s")

    print(f"  [Stage 2] CAMGWO ({cfg['n_swarms']}×{cfg['wolves_per_swarm']}, {cfg['camgwo_iters']}i)...")
    t2=time.time()
    best,f2v,c2=stage2_camgwo(X_pre,y,warm,mi,cfg)
    raw=binarize(best)
    print(f"  ✓ S2: fit={f2v:.4f} feat={raw.sum()} {time.time()-t2:.0f}s")

    print(f"  [Stage 3] SHAP pruning...")
    final=shap_prune(raw,X_pre,y,cfg)

    print(f"  [Eval] Soft Voting Ensemble (RF+XGB+LGB)...")
    t3=time.time()
    m = evaluate_ensemble(final,X_pre,y,orig_idx,feat_names,run_id,cfg)
    print(f"  ✓ Eval: {time.time()-t3:.0f}s")

    tt = time.time()-t0
    print(f"\n  ┌────────────────────────────────────────────────┐")
    print(f"  │  RUN {run_id+1} — ENSEMBLE RESULTS                    │")
    print(f"  ├────────────────────────────────────────────────┤")
    print(f"  │  Features   : {m['n_features']:>4} / {d:<6}                  │")
    print(f"  │  Accuracy   : {fmt(m['accuracy'])}                       │")
    print(f"  │  AUC (ens)  : {fmt(m['auc'])}  (RF:{fmt(m['auc_rf'])} XGB:{fmt(m['auc_xgb'])})  │")
    print(f"  │  F1         : {fmt(m['f1'])}                       │")
    print(f"  │  MCC        : {fmt(m['mcc'])}                       │")
    print(f"  │  Time       : {tt:>5.0f}s                       │")
    print(f"  └────────────────────────────────────────────────┘")
    print(f"  Baseline  → Acc=0.896, AUC=0.963")
    beats_auc = m['auc'] and m['auc'] > 0.963
    beats_acc = m['accuracy'] > 0.896
    if beats_auc and beats_acc:
        print(f"  ✅ BEATS BOTH baseline metrics")
    elif beats_auc:
        print(f"  ✅ Beats AUC | ❌ Acc needs improvement")
    elif beats_acc:
        print(f"  ✅ Beats Acc | ❌ AUC needs improvement")
    else:
        print(f"  ❌ Does not beat baseline yet")

    return {
        'run_id'           : run_id,
        'n_features'       : m['n_features'],
        'accuracy'         : m['accuracy'],
        'auc'              : m['auc'],
        'sensitivity'      : m['sensitivity'],
        'specificity'      : m['specificity'],
        'precision'        : m['precision'],
        'f1'               : m['f1'],
        'mcc'              : m['mcc'],
        'auc_rf'           : m['auc_rf'],
        'auc_xgb'          : m['auc_xgb'],
        'auc_lgb'          : m['auc_lgb'],
        'selected_features': m['sel_names'],
        'thdoa_conv'       : c1,
        'camgwo_conv'      : c2,
        'total_time_s'     : round(tt,1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# DATASET RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_dataset(name, csv_path, cfg):
    print(f"\n{'='*60}")
    print(f"  DATASET: {name}")
    print(f"{'='*60}")

    X,y,fn = load_and_preprocess(csv_path)
    os.makedirs(cfg['output_dir'], exist_ok=True)
    X_pre,orig_idx,mi = prefilter(X,y,cfg)
    d_orig = X.shape[1]
    all_results = []
    freq = {}

    for run_id in range(cfg['n_runs']):
        r = run_once(X_pre,y,orig_idx,fn,mi,run_id,cfg)
        all_results.append(r)
        for f_ in r['selected_features']:
            freq[f_] = freq.get(f_,0)+1
        ckpt = os.path.join(cfg['output_dir'],f"{name.lower()}_checkpoint.json")
        with open(ckpt,'w') as f_:
            json.dump(all_results,f_,indent=2)
        print(f"\n  [Checkpoint — run {run_id+1}/{cfg['n_runs']}]")

    def agg(k):
        v=[r[k] for r in all_results if r.get(k) is not None]
        if not v: return None,None,None
        return round(np.mean(v),4),round(np.std(v),4),round(np.max(v),4)

    acc_m,acc_s,acc_b = agg('accuracy')
    auc_m,auc_s,auc_b = agg('auc')
    f1_m, f1_s, f1_b  = agg('f1')
    mcc_m,mcc_s,mcc_b = agg('mcc')
    sens_m,sens_s,sens_b=agg('sensitivity')
    spec_m,spec_s,spec_b=agg('specificity')
    prec_m,prec_s,prec_b=agg('precision')
    nf  = [r['n_features'] for r in all_results]
    top = sorted(freq.items(),key=lambda x:x[1],reverse=True)[:20]

    summary = {
        'dataset':name, 'n_original':d_orig,
        'n_search':X_pre.shape[1], 'n_runs':cfg['n_runs'],
        'acc_mean':acc_m,'acc_std':acc_s,'acc_best':acc_b,
        'auc_mean':auc_m,'auc_std':auc_s,'auc_best':auc_b,
        'f1_mean':f1_m,'f1_std':f1_s,'f1_best':f1_b,
        'mcc_mean':mcc_m,'mcc_std':mcc_s,'mcc_best':mcc_b,
        'sens_mean':sens_m,'prec_mean':prec_m,'spec_mean':spec_m,
        'feat_mean':round(np.mean(nf),2),'feat_std':round(np.std(nf),2),
        'reduction_pct':round((1-np.mean(nf)/d_orig)*100,2),
        'top_features':top,'runs':all_results,
    }

    print(f"\n{'='*60}")
    print(f"  FINAL SUMMARY — {name}")
    print(f"{'='*60}")
    print(f"  {'Metric':<14} {'Mean':>8} {'Std':>8} {'Best':>8}")
    print(f"  {'-'*42}")
    for lbl,m,s,b in [
        ('Accuracy',   acc_m,acc_s,acc_b),
        ('AUC (ens)',  auc_m,auc_s,auc_b),
        ('Sensitivity',sens_m,None,None),
        ('Specificity',spec_m,None,None),
        ('Precision',  prec_m,None,None),
        ('F1',         f1_m,f1_s,f1_b),
        ('MCC',        mcc_m,mcc_s,mcc_b),
    ]:
        ss = fmt(s) if s else '  N/A '
        bb = fmt(b) if b else '  N/A '
        print(f"  {lbl:<14} {fmt(m):>8} {ss:>8} {bb:>8}")

    print(f"\n  Features: {summary['feat_mean']:.1f} ± {summary['feat_std']:.1f} "
          f"/ {d_orig} ({summary['reduction_pct']:.1f}% reduction)")
    print(f"\n  Baseline → RF+all: Acc=0.896, AUC=0.963")
    if auc_m and auc_m > 0.963 and acc_m and acc_m > 0.896:
        print(f"  ✅✅ BEATS BASELINE ON BOTH METRICS")
        print(f"     AUC: +{(auc_m-0.963)*100:.2f}%  Acc: +{(acc_m-0.896)*100:.2f}%")
    elif auc_m and auc_m > 0.963:
        print(f"  ✅ Beats AUC | ❌ Acc={acc_m:.4f} vs 0.896")
    else:
        print(f"  ❌ AUC={auc_m:.4f} vs 0.963 | Acc={acc_m:.4f} vs 0.896")

    out = os.path.join(cfg['output_dir'],f"{name.lower()}_results.json")
    with open(out,'w') as f_:
        json.dump(summary,f_,indent=2)
    print(f"  Saved: {out}")
    return summary


def main():
    t0 = time.time()
    print("\n"+"="*60)
    print("  SAFE-FS + SOFT VOTING ENSEMBLE")
    print("  RF + XGBoost + LightGBM on SAFE-FS selected features")
    print(f"  Runs={CONFIG['n_runs']} | THDOA={CONFIG['thdoa_iters']}i | "
          f"CAMGWO={CONFIG['camgwo_iters']}i")
    print(f"  Prefilter: all post-correlation features")
    print(f"  Fitness: RF-AUC | Eval: Ensemble AUC")
    print("="*60)

    summaries = {}

    if Path(CONFIG['b3db_path']).exists():
        summaries['B3DB'] = run_dataset('B3DB',CONFIG['b3db_path'],CONFIG)

    # Comment out Ames for quick test — uncomment for full run
    # if Path(CONFIG['ames_path']).exists():
    #     summaries['Ames'] = run_dataset('Ames',CONFIG['ames_path'],CONFIG)

    total = time.time()-t0
    if summaries:
        print(f"\n\n{'='*60}")
        print("  FINAL RESULTS — SAFE-FS + ENSEMBLE")
        print(f"{'='*60}")
        print(f"  {'Dataset':<8} {'Acc':>8} {'AUC':>8} {'F1':>8} {'MCC':>8} {'Feats':>7}")
        print(f"  {'-'*52}")
        for ds,s in summaries.items():
            print(f"  {ds:<8} {fmt(s.get('acc_mean')):>8} "
                  f"{fmt(s.get('auc_mean')):>8} "
                  f"{fmt(s.get('f1_mean')):>8} "
                  f"{fmt(s.get('mcc_mean')):>8} "
                  f"{s.get('feat_mean',0):>7.1f}")
        print(f"\n  RF+all baseline: Acc=0.896, AUC=0.963")
        print(f"  LDA-RASAR:       Acc=0.781, AUC=0.840")
        print(f"\n  Total: {total/60:.0f} min | {CONFIG['output_dir']}/")


if __name__ == '__main__':
    main()