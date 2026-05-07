"""Phases 4-6: build feature matrices, tune LGB on each, evaluate, report.

OURS     = consensus(k>=2) Mordred  +  Morgan(1024)
BASELINE = full Mordred             +  Morgan(1024)

Same load_data pipeline as final_blast.py / consensus_eval.py to match the
existing experiment exactly. Saves per-dataset JSON immediately on completion.
"""
import json, sys, time, warnings
import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              f1_score, matthews_corrcoef)

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42
N_TRIALS = 40


def load_data(csv_path, label_col='active'):
    """Identical to final_blast.py.load_data."""
    df = pd.read_csv(csv_path)
    y = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df) * 0.8))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    return MinMaxScaler().fit_transform(df.values), y, list(df.columns)


def get_consensus_indices(json_path, feat_names, k_min=2):
    d = json.load(open(json_path))
    freq = {}
    for r in d['runs']:
        for fn in r['sel_names']:
            freq[fn] = freq.get(fn, 0) + 1
    feat_set = set(feat_names)
    consensus = [f for f in freq if freq[f] >= k_min and f in feat_set]
    return np.array([feat_names.index(f) for f in consensus]), consensus


def tune_lgb(X, y, n_trials):
    def obj(t):
        p = {'objective': 'binary', 'metric': 'auc', 'verbose': -1,
             'random_state': SEED,
             'n_estimators': t.suggest_int('n_estimators', 200, 800),
             'learning_rate': t.suggest_float('learning_rate', 0.005, 0.20, log=True),
             'num_leaves': t.suggest_int('num_leaves', 15, 200),
             'max_depth': t.suggest_int('max_depth', 4, 15),
             'min_child_samples': t.suggest_int('min_child_samples', 5, 80),
             'reg_alpha': t.suggest_float('reg_alpha', 1e-8, 3.0, log=True),
             'reg_lambda': t.suggest_float('reg_lambda', 1e-8, 3.0, log=True),
             'feature_fraction': t.suggest_float('feature_fraction', 0.5, 1.0),
             'bagging_fraction': t.suggest_float('bagging_fraction', 0.5, 1.0),
             'bagging_freq': t.suggest_int('bagging_freq', 1, 15)}
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        aucs = []
        for tr, te in skf.split(X, y):
            m = lgb.LGBMClassifier(**p, n_jobs=2).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        return float(np.mean(aucs))
    s = optuna.create_study(direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=SEED))
    s.optimize(obj, n_trials=n_trials)
    return s.best_params, s.best_value


def evaluate(X, y, params):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs, accs, f1s, mccs = [], [], [], []
    full_p = {'objective': 'binary', 'metric': 'auc', 'verbose': -1,
              'random_state': SEED, **params}
    for tr, te in skf.split(X, y):
        m = lgb.LGBMClassifier(**full_p, n_jobs=2).fit(X[tr], y[tr])
        prob = m.predict_proba(X[te])[:, 1]
        pred = (prob >= 0.5).astype(int)
        aucs.append(float(roc_auc_score(y[te], prob)))
        accs.append(float(accuracy_score(y[te], pred)))
        f1s.append(float(f1_score(y[te], pred)))
        mccs.append(float(matthews_corrcoef(y[te], pred)))
    return {
        'auc': aucs, 'acc': accs, 'f1': f1s, 'mcc': mccs,
        'auc_mean': float(np.mean(aucs)), 'auc_std': float(np.std(aucs)),
        'acc_mean': float(np.mean(accs)), 'acc_std': float(np.std(accs)),
        'f1_mean':  float(np.mean(f1s)),  'f1_std':  float(np.std(f1s)),
        'mcc_mean': float(np.mean(mccs)), 'mcc_std': float(np.std(mccs)),
    }


def run_dataset(name, csv, fp_path, results_json, expect_consensus, expect_full):
    t0 = time.time()
    print(f'\n========== {name} ==========', flush=True)
    X_full, y, feat_names = load_data(csv)
    print(f'Mordred X_full: {X_full.shape}', flush=True)
    if X_full.shape[1] != expect_full:
        print(f'WARN: expected {expect_full} Mordred features, got {X_full.shape[1]}', flush=True)
    cons_idx, cons_names = get_consensus_indices(results_json, feat_names, k_min=2)
    X_cons = X_full[:, cons_idx]
    print(f'Mordred consensus k>=2: {X_cons.shape}', flush=True)
    if X_cons.shape[1] != expect_consensus:
        print(f'WARN: expected ~{expect_consensus} consensus features, got {X_cons.shape[1]}', flush=True)
    # Morgan
    fp = np.load(fp_path).astype(np.float32)
    print(f'Morgan fp: {fp.shape}', flush=True)
    assert fp.shape[0] == X_full.shape[0] == len(y), 'row mismatch!'
    # Combined matrices
    X_ours = np.hstack([X_cons, fp])
    X_base = np.hstack([X_full, fp])
    print(f'X_ours: {X_ours.shape}  X_baseline: {X_base.shape}  y: {y.shape}', flush=True)
    print(f'positives: {int(y.sum())}/{len(y)}  ({100*y.mean():.2f}%)', flush=True)

    # Tune + eval OURS
    print(f'\n[{name}] Tuning OURS (consensus + Morgan), {N_TRIALS} trials ...', flush=True)
    t1 = time.time()
    params_o, best_o = tune_lgb(X_ours, y, N_TRIALS)
    print(f'  best CV AUC during tuning: {best_o:.4f}  ({time.time()-t1:.0f}s)', flush=True)
    print(f'  best params: {params_o}', flush=True)
    print(f'[{name}] Evaluating OURS with tuned params ...', flush=True)
    t1 = time.time()
    eval_o = evaluate(X_ours, y, params_o)
    print(f'  OURS  AUC={eval_o["auc_mean"]:.4f} ± {eval_o["auc_std"]:.4f}'
          f'  Acc={eval_o["acc_mean"]:.4f}  F1={eval_o["f1_mean"]:.4f}'
          f'  MCC={eval_o["mcc_mean"]:.4f}  ({time.time()-t1:.0f}s)', flush=True)

    # Tune + eval BASELINE
    print(f'\n[{name}] Tuning BASELINE (full Mordred + Morgan), {N_TRIALS} trials ...', flush=True)
    t1 = time.time()
    params_b, best_b = tune_lgb(X_base, y, N_TRIALS)
    print(f'  best CV AUC during tuning: {best_b:.4f}  ({time.time()-t1:.0f}s)', flush=True)
    print(f'  best params: {params_b}', flush=True)
    print(f'[{name}] Evaluating BASELINE with tuned params ...', flush=True)
    t1 = time.time()
    eval_b = evaluate(X_base, y, params_b)
    print(f'  BASE  AUC={eval_b["auc_mean"]:.4f} ± {eval_b["auc_std"]:.4f}'
          f'  Acc={eval_b["acc_mean"]:.4f}  F1={eval_b["f1_mean"]:.4f}'
          f'  MCC={eval_b["mcc_mean"]:.4f}  ({time.time()-t1:.0f}s)', flush=True)

    delta = eval_o['auc_mean'] - eval_b['auc_mean']
    print(f'\n[{name}] Δ AUC (ours - baseline) = {delta:+.4f}', flush=True)

    out = {
        'dataset': name,
        'n_rows': int(len(y)),
        'n_pos': int(y.sum()),
        'n_mordred_full': int(X_full.shape[1]),
        'n_mordred_consensus': int(X_cons.shape[1]),
        'n_morgan': int(fp.shape[1]),
        'X_ours_shape': list(X_ours.shape),
        'X_baseline_shape': list(X_base.shape),
        'ours': {'params': params_o, 'tune_best_cv_auc': best_o, **eval_o},
        'baseline': {'params': params_b, 'tune_best_cv_auc': best_b, **eval_b},
        'delta_auc_ours_minus_baseline': delta,
        'wall_seconds': time.time() - t0,
    }
    with open(f'fp_results_{name.lower()}.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f'[{name}] Saved fp_results_{name.lower()}.json   total {time.time()-t0:.0f}s', flush=True)
    return out


def report(b_out, a_out):
    print('\n' + '=' * 72, flush=True)
    print('FINAL SUMMARY', flush=True)
    print('=' * 72, flush=True)
    pubs = {'B3DB': 0.9558, 'Ames': 0.9071}
    prior = {'B3DB': ('final_blast hybrid (no FP)', 0.9595),
             'Ames': ('consensus k>=2 (no FP)', 0.9147)}
    for out in (b_out, a_out):
        n = out['dataset']
        o, b = out['ours'], out['baseline']
        print(f'\n{n}:')
        print(f'  OURS     AUC={o["auc_mean"]:.4f}±{o["auc_std"]:.4f}'
              f'  Acc={o["acc_mean"]:.4f}  F1={o["f1_mean"]:.4f}  MCC={o["mcc_mean"]:.4f}')
        print(f'  BASELINE AUC={b["auc_mean"]:.4f}±{b["auc_std"]:.4f}'
              f'  Acc={b["acc_mean"]:.4f}  F1={b["f1_mean"]:.4f}  MCC={b["mcc_mean"]:.4f}')
        d_pub = o['auc_mean'] - pubs[n]
        d_base = o['auc_mean'] - b['auc_mean']
        d_prior = o['auc_mean'] - prior[n][1]
        print(f'  Δ vs published baseline ({pubs[n]:.4f}):  {d_pub:+.4f}')
        print(f'  Δ vs this-script tuned baseline:        {d_base:+.4f}')
        print(f'  Δ vs prior {prior[n][0]} ({prior[n][1]:.4f}): {d_prior:+.4f}')
        meaningful = abs(d_base) > 0.005
        winner = 'OURS' if d_base > 0 else ('BASELINE' if d_base < 0 else 'tie')
        print(f'  Winner: {winner}  (|Δ|>0.005 meaningful? {"YES" if meaningful else "NO"})')


if __name__ == '__main__':
    only = sys.argv[1] if len(sys.argv) > 1 else 'both'
    b_out, a_out = None, None
    if only in ('both', 'b3db'):
        b_out = run_dataset('B3DB', 'b3db_preprocessed.csv', 'fp_b3db_morgan.npy',
                            'results_thdoa_lgb/b3db_results.json',
                            expect_consensus=191, expect_full=1328)
    if only in ('both', 'ames'):
        a_out = run_dataset('Ames', 'ames_preprocessed.csv', 'fp_ames_morgan.npy',
                            'results_thdoa_lgb/ames_results.json',
                            expect_consensus=254, expect_full=1280)
    if b_out and a_out:
        report(b_out, a_out)
