
"""
tune_ensemble.py
Tune LGB on THDOA-CAMGWO selected feature subsets + ensemble predictions.
"""

import json, numpy as np, optuna, lightgbm as lgb
import pandas as pd, warnings
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              f1_score, matthews_corrcoef)
from scipy.stats import wilcoxon

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42

def load_data(csv_path, label_col='active', missing_thresh=0.20):
    """Exact same preprocessing as your existing pipeline."""
    df = pd.read_csv(csv_path)
    y  = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col])
    df = df.select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df) * (1 - missing_thresh)))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    X  = MinMaxScaler().fit_transform(df.values)
    return X, y, list(df.columns)

def get_top_subsets(json_path, feat_names, top_k=3):
    d    = json.load(open(json_path))
    runs = sorted(d['runs'], key=lambda r: -r['auc'])[:top_k]
    out  = []
    for r in runs:
        names   = r['sel_names']
        indices = np.array([feat_names.index(n) for n in names
                            if n in feat_names])
        matched = len(indices)
        out.append({'indices': indices, 'n': matched, 'orig_auc': r['auc']})
        if matched < len(names):
            print(f"  ⚠  {len(names)-matched} names not found in CSV columns")
    return out

def tune_lgb(X_sub, y, n_trials=40):
    def obj(trial):
        p = {
            'objective'       : 'binary',
            'metric'          : 'auc',
            'verbose'         : -1,
            'random_state'    : SEED,
            'n_estimators'    : trial.suggest_int  ('n_estimators',     100, 600),
            'learning_rate'   : trial.suggest_float('learning_rate',  0.01, 0.20, log=True),
            'num_leaves'      : trial.suggest_int  ('num_leaves',       15, 127),
            'max_depth'       : trial.suggest_int  ('max_depth',         3,  12),
            'min_child_samples': trial.suggest_int ('min_child_samples',  5,  50),
            'reg_alpha'       : trial.suggest_float('reg_alpha',      1e-8, 1.0, log=True),
            'reg_lambda'      : trial.suggest_float('reg_lambda',     1e-8, 1.0, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
            'bagging_freq'    : trial.suggest_int  ('bagging_freq',      1,  10),
        }
        skf  = StratifiedKFold(5, shuffle=True, random_state=SEED)
        aucs = []
        for tr, te in skf.split(X_sub, y):
            m = lgb.LGBMClassifier(**p)
            m.fit(X_sub[tr], y[tr])
            aucs.append(roc_auc_score(y[te],
                                      m.predict_proba(X_sub[te])[:, 1]))
        return np.mean(aucs)
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(obj, n_trials=n_trials)
    return study.best_params, study.best_value

def best_threshold(probs, labels):
    best_t, best_a = 0.5, 0.0
    for t in np.arange(0.25, 0.76, 0.01):
        a = accuracy_score(labels, (probs > t).astype(int))
        if a > best_a:
            best_a, best_t = a, t
    return best_t

def evaluate_ensemble(X, y, subsets, params_list):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rng = np.random.RandomState(SEED)
    aucs, accs, f1s, mccs = [], [], [], []
    for tr, te in skf.split(X, y):
        # Inner 80/20 split on training for threshold tuning
        val_flag = rng.rand(len(tr)) < 0.2
        ti, vi   = np.where(~val_flag)[0], np.where(val_flag)[0]
        val_p    = np.zeros(len(vi))
        te_p     = np.zeros(len(te))
        for sub, p in zip(subsets, params_list):
            idx = sub['indices']
            m   = lgb.LGBMClassifier(**p, random_state=SEED, verbose=-1)
            m.fit(X[tr[ti]][:, idx], y[tr[ti]])
            val_p += m.predict_proba(X[tr[vi]][:, idx])[:, 1]
            te_p  += m.predict_proba(X[te][:,    idx])[:, 1]
        val_p /= len(subsets)
        te_p  /= len(subsets)
        thr = best_threshold(val_p, y[tr[vi]])
        pc  = (te_p > thr).astype(int)
        aucs.append(roc_auc_score    (y[te], te_p))
        accs.append(accuracy_score   (y[te], pc))
        f1s .append(f1_score         (y[te], pc))
        mccs.append(matthews_corrcoef(y[te], pc))
    return aucs, accs, f1s, mccs

def evaluate_baseline(X, y, params):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rng = np.random.RandomState(SEED)
    aucs, accs, f1s, mccs = [], [], [], []
    for tr, te in skf.split(X, y):
        val_flag = rng.rand(len(tr)) < 0.2
        ti, vi   = np.where(~val_flag)[0], np.where(val_flag)[0]
        m = lgb.LGBMClassifier(**params, random_state=SEED, verbose=-1)
        m.fit(X[tr[ti]], y[tr[ti]])
        val_p = m.predict_proba(X[tr[vi]])[:, 1]
        te_p  = m.predict_proba(X[te])[:,   1]
        thr   = best_threshold(val_p, y[tr[vi]])
        pc    = (te_p > thr).astype(int)
        aucs.append(roc_auc_score    (y[te], te_p))
        accs.append(accuracy_score   (y[te], pc))
        f1s .append(f1_score         (y[te], pc))
        mccs.append(matthews_corrcoef(y[te], pc))
    return aucs, accs, f1s, mccs

def run(name, csv_path, json_path, top_k=3, n_trials=40):
    print(f"\n{'='*60}\n  {name}\n{'='*60}")

    X, y, feat_names = load_data(csv_path)
    print(f"  Loaded: {X.shape[0]} samples x {X.shape[1]} features | "
          f"classes={np.bincount(y)}")

    subsets = get_top_subsets(json_path, feat_names, top_k)
    print(f"  Top-{top_k} subsets: features={[s['n'] for s in subsets]}  "
          f"orig_AUCs={[round(s['orig_auc'],4) for s in subsets]}")

    print(f"\n  Tuning LGB on each subset ({n_trials} Optuna trials)...")
    params_list = []
    for i, sub in enumerate(subsets):
        print(f"    Subset {i+1} ({sub['n']} features)...", end=' ', flush=True)
        p, cv_auc = tune_lgb(X[:, sub['indices']], y, n_trials)
        params_list.append(p)
        print(f"tuned CV AUC = {cv_auc:.4f}")

    print(f"\n  Tuning baseline LGB on ALL {X.shape[1]} features...",
          end=' ', flush=True)
    bp, b_cv = tune_lgb(X, y, n_trials)
    print(f"tuned baseline AUC = {b_cv:.4f}")

    print(f"\n  Ensemble evaluation (5-fold CV + threshold tuning)...", flush=True)
    e_auc, e_acc, e_f1, e_mcc = evaluate_ensemble(X, y, subsets, params_list)

    print(f"  Baseline evaluation (5-fold CV + threshold tuning)...", flush=True)
    b_auc, b_acc, b_f1, b_mcc = evaluate_baseline(X, y, bp)

    mean_feats = int(np.mean([s['n'] for s in subsets]))

    print(f"\n  {'─'*54}")
    print(f"  {'':20} {'AUC':>8} {'Acc':>8} {'F1':>8} {'MCC':>8}")
    print(f"  {'─'*54}")
    print(f"  {'OURS (ensemble)':20} "
          f"{np.mean(e_auc):8.4f} {np.mean(e_acc):8.4f} "
          f"{np.mean(e_f1):8.4f} {np.mean(e_mcc):8.4f}")
    print(f"  {'±':20} "
          f"{np.std(e_auc):8.4f} {np.std(e_acc):8.4f} "
          f"{np.std(e_f1):8.4f} {np.std(e_mcc):8.4f}")
    print(f"  {'BASELINE (tuned)':20} "
          f"{np.mean(b_auc):8.4f} {np.mean(b_acc):8.4f} "
          f"{np.mean(b_f1):8.4f} {np.mean(b_mcc):8.4f}")
    print(f"  {'─'*54}")
    print(f"  Features used: {mean_feats} of {X.shape[1]} "
          f"({100*mean_feats/X.shape[1]:.1f}%)")

    print(f"\n  Wilcoxon signed-rank tests (5-fold paired):")
    for mn, ev, bv in [('AUC',e_auc,b_auc),('Acc',e_acc,b_acc),
                        ('F1', e_f1, b_f1), ('MCC',e_mcc,b_mcc)]:
        diff = np.mean(ev) - np.mean(bv)
        try:
            _, p = wilcoxon(ev, bv)
            win  = '✅ OURS WINS' if diff > 0 else '❌ BEHIND   '
            sig  = 'significant (p<0.05)' if p < 0.05 else 'equivalent  (p>0.05)'
            print(f"    {mn:4}: {win}  Δ={diff:+.4f}  p={p:.4f}  → {sig}")
        except Exception as ex:
            print(f"    {mn:4}: Δ={diff:+.4f}  ({ex})")

if __name__ == '__main__':
    run('B3DB', 'b3db_preprocessed.csv',
        'results_thdoa_lgb/b3db_results.json', top_k=3, n_trials=40)
    run('Ames', 'ames_preprocessed.csv',
        'results_thdoa_lgb/ames_results.json',  top_k=3, n_trials=40)
