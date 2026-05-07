"""
consensus_eval.py - lower threshold version
"""

import json, numpy as np, optuna, lightgbm as lgb
import pandas as pd, warnings
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              f1_score, matthews_corrcoef)

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42

def load_data(csv_path, label_col='active', missing_thresh=0.20):
    df = pd.read_csv(csv_path)
    y  = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col])
    df = df.select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df) * (1 - missing_thresh)))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    X  = MinMaxScaler().fit_transform(df.values)
    return X, y, list(df.columns)

def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)

def stability_metrics(runs):
    sets = [set(r['sel_names']) for r in runs]
    pairs = list(combinations(range(len(sets)), 2))
    jaccs = [jaccard(sets[i], sets[j]) for i,j in pairs]
    return np.mean(jaccs), np.std(jaccs), np.min(jaccs), np.max(jaccs)

def feature_frequency(runs):
    freq = {}
    for r in runs:
        for fn in r['sel_names']:
            freq[fn] = freq.get(fn, 0) + 1
    return freq

def tune_lgb(X_sub, y, n_trials=30):
    def obj(t):
        p = {'objective':'binary','metric':'auc','verbose':-1,'random_state':SEED,
             'n_estimators': t.suggest_int('n_estimators',150,500),
             'learning_rate': t.suggest_float('learning_rate',0.01,0.20,log=True),
             'num_leaves': t.suggest_int('num_leaves',15,127),
             'max_depth': t.suggest_int('max_depth',3,12),
             'min_child_samples': t.suggest_int('min_child_samples',5,50),
             'reg_alpha': t.suggest_float('reg_alpha',1e-8,1.0,log=True),
             'reg_lambda': t.suggest_float('reg_lambda',1e-8,1.0,log=True),
             'feature_fraction': t.suggest_float('feature_fraction',0.6,1.0),
             'bagging_fraction': t.suggest_float('bagging_fraction',0.6,1.0),
             'bagging_freq': t.suggest_int('bagging_freq',1,10)}
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        aucs=[]
        for tr,te in skf.split(X_sub,y):
            m = lgb.LGBMClassifier(**p); m.fit(X_sub[tr],y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X_sub[te])[:,1]))
        return np.mean(aucs)
    s = optuna.create_study(direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=SEED))
    s.optimize(obj, n_trials=n_trials)
    return s.best_params

def evaluate(X_sub, y, params):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs, accs, f1s, mccs = [], [], [], []
    for tr, te in skf.split(X_sub, y):
        m = lgb.LGBMClassifier(**params, random_state=SEED, verbose=-1)
        m.fit(X_sub[tr], y[tr])
        p = m.predict_proba(X_sub[te])[:,1]
        pc = (p > 0.5).astype(int)
        aucs.append(roc_auc_score(y[te], p))
        accs.append(accuracy_score(y[te], pc))
        f1s.append(f1_score(y[te], pc))
        mccs.append(matthews_corrcoef(y[te], pc))
    return aucs, accs, f1s, mccs

def run(name, csv_path, json_path):
    print(f"\n{'='*60}\n  {name}\n{'='*60}")
    X, y, feat_names = load_data(csv_path)
    feat_set = set(feat_names)
    d = json.load(open(json_path))
    runs = d['runs']

    m, s, mn, mx = stability_metrics(runs)
    k_mean = np.mean([r['n_features'] for r in runs])
    rand_jaccard = k_mean / (2*X.shape[1] - k_mean)
    print(f"\n  STABILITY (pairwise Jaccard, {len(runs)} runs):")
    print(f"    Mean: {m:.4f}  Std: {s:.4f}  Min: {mn:.4f}  Max: {mx:.4f}")
    print(f"    Random expected (k={k_mean:.0f}, n={X.shape[1]}): {rand_jaccard:.4f}")
    print(f"    Stability ratio vs random: {m/rand_jaccard:.1f}x")

    freq = feature_frequency(runs)
    print(f"\n  FREQUENCY DISTRIBUTION (total unique: {len(freq)}):")
    for k in [5, 4, 3, 2, 1]:
        n = sum(1 for v in freq.values() if v >= k)
        print(f"    Features in >={k}/10 runs: {n}")

    print(f"\n  CONSENSUS SUBSET EVALUATION:")
    best = None
    for k in [5, 4, 3, 2]:
        cons = [f for f in freq if freq[f] >= k and f in feat_set]
        if len(cons) < 5:
            print(f"    k>={k}: only {len(cons)} features - skipping")
            continue
        idx = np.array([feat_names.index(f) for f in cons])
        params = tune_lgb(X[:, idx], y, n_trials=30)
        aucs, accs, f1s, mccs = evaluate(X[:, idx], y, params)
        print(f"    k>={k}: {len(cons):3d} features  | "
              f"AUC={np.mean(aucs):.4f}+/-{np.std(aucs):.4f}  "
              f"Acc={np.mean(accs):.4f}  F1={np.mean(f1s):.4f}  MCC={np.mean(mccs):.4f}")
        if best is None or np.mean(aucs) > best['auc']:
            best = {'k':k, 'n':len(cons), 'features':cons,
                    'auc':np.mean(aucs), 'auc_std':np.std(aucs),
                    'acc':np.mean(accs), 'f1':np.mean(f1s), 'mcc':np.mean(mccs)}

    if best is None:
        print(f"\n  No consensus subset reached 5 features at any threshold.")
        return None
    print(f"\n  BEST: k>={best['k']}, {best['n']} features, AUC={best['auc']:.4f}")
    print(f"    Acc={best['acc']:.4f}  F1={best['f1']:.4f}  MCC={best['mcc']:.4f}")
    return best

if __name__ == '__main__':
    b = run('B3DB', 'b3db_preprocessed.csv', 'results_thdoa_lgb/b3db_results.json')
    a = run('Ames', 'ames_preprocessed.csv', 'results_thdoa_lgb/ames_results.json')
    print("\n  === SUMMARY ===")
    if b: print(f"  B3DB: {b['n']} feat, AUC={b['auc']:.4f}, Acc={b['acc']:.4f}")
    if a: print(f"  Ames: {a['n']} feat, AUC={a['auc']:.4f}, Acc={a['acc']:.4f}")
