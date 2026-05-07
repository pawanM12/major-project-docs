"""
final_stack.py - corrected version
Stacking ensemble (LGB + XGBoost + RandomForest) on consensus k>=2 features
vs same stacking on full features (fair comparison).
"""
import json, numpy as np, pandas as pd, warnings
import lightgbm as lgb
from xgboost import XGBClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              f1_score, matthews_corrcoef)
from scipy.stats import wilcoxon

warnings.filterwarnings('ignore')
SEED = 42

def load_data(csv_path, label_col='active'):
    df = pd.read_csv(csv_path)
    y  = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df) * 0.8))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    X  = MinMaxScaler().fit_transform(df.values)
    return X, y, list(df.columns)

def get_consensus_indices(json_path, feat_names, k_min=2):
    """feat_names must be a LIST (we call .index on it)."""
    d = json.load(open(json_path))
    freq = {}
    for r in d['runs']:
        for fn in r['sel_names']:
            freq[fn] = freq.get(fn, 0) + 1
    feat_set = set(feat_names)
    consensus = [f for f in freq if freq[f] >= k_min and f in feat_set]
    return np.array([feat_names.index(f) for f in consensus]), len(consensus)

def make_stack():
    base = [
        ('lgb', lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=63,
            max_depth=8, min_child_samples=20, reg_alpha=0.1, reg_lambda=0.1,
            random_state=SEED, verbose=-1, n_jobs=2)),
        ('xgb', XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            min_child_weight=5, subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.1, reg_lambda=0.1,
            random_state=SEED, eval_metric='logloss', verbosity=0, n_jobs=2)),
        ('rf', RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_split=5,
            random_state=SEED, n_jobs=2)),
    ]
    return StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(C=1.0, max_iter=2000, random_state=SEED),
        cv=3, n_jobs=1, passthrough=False
    )

def evaluate(X, y, label):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs, accs, f1s, mccs = [], [], [], []
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        print(f"    [{label}] Fold {fold+1}/5...", flush=True)
        clf = make_stack()
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        pc = (p > 0.5).astype(int)
        aucs.append(roc_auc_score(y[te], p))
        accs.append(accuracy_score(y[te], pc))
        f1s.append(f1_score(y[te], pc))
        mccs.append(matthews_corrcoef(y[te], pc))
    return aucs, accs, f1s, mccs

def run(name, csv_path, json_path):
    print(f"\n{'='*60}\n  {name}\n{'='*60}", flush=True)
    X, y, feat_names = load_data(csv_path)
    print(f"  Data: {X.shape[0]} x {X.shape[1]}", flush=True)
    
    idx, n_cons = get_consensus_indices(json_path, feat_names, k_min=2)
    print(f"  Consensus k>=2 features: {n_cons}", flush=True)
    
    print(f"\n  STACKING on consensus features ({n_cons}):", flush=True)
    o_auc, o_acc, o_f1, o_mcc = evaluate(X[:, idx], y, "consensus")
    
    print(f"\n  STACKING on FULL features ({X.shape[1]}):", flush=True)
    b_auc, b_acc, b_f1, b_mcc = evaluate(X, y, "full")
    
    print(f"\n  --- RESULTS [{name}] ---", flush=True)
    print(f"  OURS ({n_cons:4d} feat): AUC={np.mean(o_auc):.4f}+/-{np.std(o_auc):.4f}  "
          f"Acc={np.mean(o_acc):.4f}  F1={np.mean(o_f1):.4f}  MCC={np.mean(o_mcc):.4f}")
    print(f"  FULL ({X.shape[1]:4d} feat): AUC={np.mean(b_auc):.4f}+/-{np.std(b_auc):.4f}  "
          f"Acc={np.mean(b_acc):.4f}  F1={np.mean(b_f1):.4f}  MCC={np.mean(b_mcc):.4f}")
    
    for mn, ev, bv in [('AUC',o_auc,b_auc),('Acc',o_acc,b_acc),
                        ('F1',o_f1,b_f1),('MCC',o_mcc,b_mcc)]:
        d = np.mean(ev) - np.mean(bv)
        try:
            _, p = wilcoxon(ev, bv)
            sig = 'sig' if p < 0.05 else 'equiv'
        except Exception:
            p, sig = 1.0, 'n/a'
        res = 'WIN' if d > 0 else 'BEHIND'
        print(f"  {mn}: {res:6s}  delta={d:+.4f}  Wilcoxon p={p:.4f} [{sig}]")

if __name__ == '__main__':
    run('B3DB', 'b3db_preprocessed.csv', 'results_thdoa_lgb/b3db_results.json')
    run('Ames', 'ames_preprocessed.csv', 'results_thdoa_lgb/ames_results.json')
