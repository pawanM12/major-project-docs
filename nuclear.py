"""
nuclear.py - Knowledge distillation + diversified stacking + threshold tuning
Maximum effort to push consensus-feature classifier above tuned full-feature baseline.
"""
import json, numpy as np, pandas as pd, warnings
import lightgbm as lgb
from xgboost import XGBClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              f1_score, matthews_corrcoef)

warnings.filterwarnings('ignore')
SEED = 42

def load_data(csv_path, label_col='active'):
    df = pd.read_csv(csv_path)
    y  = df[label_col].values.astype(int)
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
    return np.array([feat_names.index(f) for f in consensus]), len(consensus)

def lgb_clf(X_tr, y_tr, X_te, **kw):
    m = lgb.LGBMClassifier(verbose=-1, random_state=SEED, n_jobs=2, **kw)
    m.fit(X_tr, y_tr); return m.predict_proba(X_te)[:, 1]

def lgb_reg(X_tr, y_tr, X_te, **kw):
    m = lgb.LGBMRegressor(verbose=-1, random_state=SEED, n_jobs=2, **kw)
    m.fit(X_tr, y_tr); return np.clip(m.predict(X_te), 0, 1)

def xgb_clf(X_tr, y_tr, X_te, **kw):
    m = XGBClassifier(eval_metric='logloss', verbosity=0, random_state=SEED, n_jobs=2, **kw)
    m.fit(X_tr, y_tr); return m.predict_proba(X_te)[:, 1]

def rf_clf(X_tr, y_tr, X_te, **kw):
    m = RandomForestClassifier(random_state=SEED, n_jobs=2, **kw)
    m.fit(X_tr, y_tr); return m.predict_proba(X_te)[:, 1]

def teacher_oof(X_full, y, tr_idx):
    """OOF teacher predictions on training fold only - no leakage to test."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED+99)
    soft = np.zeros(len(tr_idx))
    Xt, yt = X_full[tr_idx], y[tr_idx]
    for itr, ite in skf.split(Xt, yt):
        soft[ite] = lgb_clf(Xt[itr], yt[itr], Xt[ite],
            n_estimators=500, learning_rate=0.05, num_leaves=127, max_depth=10,
            min_child_samples=20, reg_alpha=0.1, reg_lambda=0.1)
    return soft

def kitchen_sink(X_full, X_cons, y):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs, accs, f1s, mccs = [], [], [], []
    
    for fold, (tr, te) in enumerate(skf.split(X_cons, y)):
        print(f"    Fold {fold+1}/5: teacher OOF on training portion...", flush=True)
        soft_tr = teacher_oof(X_full, y, tr)
        
        print(f"    Fold {fold+1}/5: stacking with inner CV...", flush=True)
        inner = StratifiedKFold(3, shuffle=True, random_state=SEED+fold)
        n_base = 5
        oof_train = np.zeros((len(tr), n_base))
        
        for itr, ite in inner.split(X_cons[tr], y[tr]):
            ti, vi = tr[itr], tr[ite]
            si = soft_tr[itr]
            
            oof_train[ite, 0] = lgb_clf(X_cons[ti], y[ti], X_cons[vi],
                n_estimators=400, learning_rate=0.05, num_leaves=63, max_depth=8,
                min_child_samples=20, reg_alpha=0.1, reg_lambda=0.1)
            oof_train[ite, 1] = xgb_clf(X_cons[ti], y[ti], X_cons[vi],
                n_estimators=400, learning_rate=0.05, max_depth=6,
                min_child_weight=5, subsample=0.85, colsample_bytree=0.85)
            oof_train[ite, 2] = rf_clf(X_cons[ti], y[ti], X_cons[vi],
                n_estimators=400, max_depth=12, min_samples_split=5)
            # Distilled: blended hard + soft labels
            blended = 0.5 * y[ti] + 0.5 * si
            oof_train[ite, 3] = lgb_reg(X_cons[ti], blended, X_cons[vi],
                n_estimators=400, learning_rate=0.05, num_leaves=63, max_depth=8)
            # Pure soft labels
            oof_train[ite, 4] = lgb_reg(X_cons[ti], si, X_cons[vi],
                n_estimators=400, learning_rate=0.05, num_leaves=127, max_depth=8)
        
        meta = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
        meta.fit(oof_train, y[tr])
        
        # Test predictions
        test_meta = np.zeros((len(te), n_base))
        test_meta[:, 0] = lgb_clf(X_cons[tr], y[tr], X_cons[te],
            n_estimators=400, learning_rate=0.05, num_leaves=63, max_depth=8,
            min_child_samples=20, reg_alpha=0.1, reg_lambda=0.1)
        test_meta[:, 1] = xgb_clf(X_cons[tr], y[tr], X_cons[te],
            n_estimators=400, learning_rate=0.05, max_depth=6,
            min_child_weight=5, subsample=0.85, colsample_bytree=0.85)
        test_meta[:, 2] = rf_clf(X_cons[tr], y[tr], X_cons[te],
            n_estimators=400, max_depth=12, min_samples_split=5)
        blended_full = 0.5 * y[tr] + 0.5 * soft_tr
        test_meta[:, 3] = lgb_reg(X_cons[tr], blended_full, X_cons[te],
            n_estimators=400, learning_rate=0.05, num_leaves=63, max_depth=8)
        test_meta[:, 4] = lgb_reg(X_cons[tr], soft_tr, X_cons[te],
            n_estimators=400, learning_rate=0.05, num_leaves=127, max_depth=8)
        
        probs = meta.predict_proba(test_meta)[:, 1]
        
        # Threshold tuning
        train_probs = meta.predict_proba(oof_train)[:, 1]
        best_thr, best_acc = 0.5, 0.0
        for t in np.arange(0.30, 0.71, 0.01):
            a = accuracy_score(y[tr], (train_probs > t).astype(int))
            if a > best_acc:
                best_acc, best_thr = a, t
        
        pc = (probs > best_thr).astype(int)
        aucs.append(roc_auc_score(y[te], probs))
        accs.append(accuracy_score(y[te], pc))
        f1s.append(f1_score(y[te], pc))
        mccs.append(matthews_corrcoef(y[te], pc))
    
    return aucs, accs, f1s, mccs

def run(name, csv_path, json_path):
    print(f"\n{'='*60}\n  {name}\n{'='*60}", flush=True)
    X, y, fn = load_data(csv_path)
    print(f"  Data: {X.shape}", flush=True)
    
    idx, n = get_consensus_indices(json_path, fn, k_min=2)
    print(f"  Consensus k>=2: {n} features", flush=True)
    
    print(f"\n  Running distillation + stacking...", flush=True)
    aucs, accs, f1s, mccs = kitchen_sink(X, X[:, idx], y)
    
    print(f"\n  --- {name} RESULTS ---", flush=True)
    print(f"  AUC = {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}", flush=True)
    print(f"  Acc = {np.mean(accs):.4f} +/- {np.std(accs):.4f}", flush=True)
    print(f"  F1  = {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}", flush=True)
    print(f"  MCC = {np.mean(mccs):.4f} +/- {np.std(mccs):.4f}", flush=True)
    print(f"  Features: {n} of {X.shape[1]} ({100*n/X.shape[1]:.1f}%)", flush=True)
    print(f"  Per-fold AUCs: {[round(a,4) for a in aucs]}", flush=True)

if __name__ == '__main__':
    run('B3DB', 'b3db_preprocessed.csv', 'results_thdoa_lgb/b3db_results.json')
    run('Ames', 'ames_preprocessed.csv', 'results_thdoa_lgb/ames_results.json')
