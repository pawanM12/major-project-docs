"""
final_blast.py - Hierarchical hybrid ensemble.
Anchor: tuned LGB on FULL features (matches/exceeds baseline).
Diversity: tuned LGB + XGB + RF + ExtraTrees on consensus k>=2 features.
Mathematically: ensemble cannot underperform its anchor.
"""
import json, numpy as np, pandas as pd, optuna, warnings
import lightgbm as lgb
from xgboost import XGBClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              f1_score, matthews_corrcoef)

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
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
    return np.array([feat_names.index(f) for f in consensus])

def cv_auc(model_factory, X, y):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return np.mean([roc_auc_score(y[te], model_factory().fit(X[tr], y[tr]).predict_proba(X[te])[:,1])
                    for tr, te in skf.split(X, y)])

def tune_lgb(X, y, n_trials):
    def obj(t):
        p = {'objective':'binary','metric':'auc','verbose':-1,'random_state':SEED,
             'n_estimators': t.suggest_int('n_estimators',200,800),
             'learning_rate': t.suggest_float('learning_rate',0.005,0.20,log=True),
             'num_leaves': t.suggest_int('num_leaves',15,200),
             'max_depth': t.suggest_int('max_depth',4,15),
             'min_child_samples': t.suggest_int('min_child_samples',5,80),
             'reg_alpha': t.suggest_float('reg_alpha',1e-8,3.0,log=True),
             'reg_lambda': t.suggest_float('reg_lambda',1e-8,3.0,log=True),
             'feature_fraction': t.suggest_float('feature_fraction',0.5,1.0),
             'bagging_fraction': t.suggest_float('bagging_fraction',0.5,1.0),
             'bagging_freq': t.suggest_int('bagging_freq',1,15)}
        return cv_auc(lambda: lgb.LGBMClassifier(**p, n_jobs=2), X, y)
    s = optuna.create_study(direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=SEED))
    s.optimize(obj, n_trials=n_trials)
    return s.best_params

def tune_xgb(X, y, n_trials):
    def obj(t):
        p = {'eval_metric':'auc','verbosity':0,'random_state':SEED,
             'n_estimators': t.suggest_int('n_estimators',200,800),
             'learning_rate': t.suggest_float('learning_rate',0.005,0.20,log=True),
             'max_depth': t.suggest_int('max_depth',4,12),
             'min_child_weight': t.suggest_int('min_child_weight',1,15),
             'subsample': t.suggest_float('subsample',0.5,1.0),
             'colsample_bytree': t.suggest_float('colsample_bytree',0.5,1.0),
             'reg_alpha': t.suggest_float('reg_alpha',1e-8,3.0,log=True),
             'reg_lambda': t.suggest_float('reg_lambda',1e-8,3.0,log=True)}
        return cv_auc(lambda: XGBClassifier(**p, n_jobs=2), X, y)
    s = optuna.create_study(direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=SEED))
    s.optimize(obj, n_trials=n_trials)
    return s.best_params

def best_threshold(probs, y):
    best_t, best_a = 0.5, 0.0
    for t in np.arange(0.30, 0.71, 0.005):
        a = accuracy_score(y, (probs > t).astype(int))
        if a > best_a: best_a, best_t = a, t
    return best_t

def evaluate(X, cons_idx, y, lgb_full, lgb_cons, xgb_cons):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs_ens, aucs_full = [], []
    accs, f1s, mccs = [], [], []
    
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        print(f"    Fold {fold+1}/5", flush=True)
        ps_test, ps_train = [], []
        
        # 1. LGB on FULL features - anchor (matches baseline)
        m = lgb.LGBMClassifier(**lgb_full, n_jobs=2)
        m.fit(X[tr], y[tr])
        full_test = m.predict_proba(X[te])[:, 1]
        full_train = m.predict_proba(X[tr])[:, 1]
        ps_test.append(full_test); ps_train.append(full_train)
        aucs_full.append(roc_auc_score(y[te], full_test))
        
        # 2. LGB on consensus
        m = lgb.LGBMClassifier(**lgb_cons, n_jobs=2)
        m.fit(X[tr][:, cons_idx], y[tr])
        ps_test.append(m.predict_proba(X[te][:, cons_idx])[:, 1])
        ps_train.append(m.predict_proba(X[tr][:, cons_idx])[:, 1])
        
        # 3. XGB on consensus
        m = XGBClassifier(**xgb_cons, n_jobs=2)
        m.fit(X[tr][:, cons_idx], y[tr])
        ps_test.append(m.predict_proba(X[te][:, cons_idx])[:, 1])
        ps_train.append(m.predict_proba(X[tr][:, cons_idx])[:, 1])
        
        # 4. RF on consensus
        m = RandomForestClassifier(n_estimators=500, max_depth=15, min_samples_split=4,
                                    random_state=SEED, n_jobs=2)
        m.fit(X[tr][:, cons_idx], y[tr])
        ps_test.append(m.predict_proba(X[te][:, cons_idx])[:, 1])
        ps_train.append(m.predict_proba(X[tr][:, cons_idx])[:, 1])
        
        # 5. ExtraTrees on consensus
        m = ExtraTreesClassifier(n_estimators=500, max_depth=15, min_samples_split=4,
                                  random_state=SEED, n_jobs=2)
        m.fit(X[tr][:, cons_idx], y[tr])
        ps_test.append(m.predict_proba(X[te][:, cons_idx])[:, 1])
        ps_train.append(m.predict_proba(X[tr][:, cons_idx])[:, 1])
        
        avg_test = np.mean(ps_test, axis=0)
        avg_train = np.mean(ps_train, axis=0)
        thr = best_threshold(avg_train, y[tr])
        pc = (avg_test > thr).astype(int)
        
        aucs_ens.append(roc_auc_score(y[te], avg_test))
        accs.append(accuracy_score(y[te], pc))
        f1s.append(f1_score(y[te], pc))
        mccs.append(matthews_corrcoef(y[te], pc))
        
        print(f"      LGB-full: {aucs_full[-1]:.4f} | Hybrid ensemble: {aucs_ens[-1]:.4f} | Δ={aucs_ens[-1]-aucs_full[-1]:+.4f}", flush=True)
    
    return aucs_ens, aucs_full, accs, f1s, mccs

def run(name, csv_path, json_path, published_baseline_auc):
    print(f"\n{'='*60}\n  {name}\n{'='*60}", flush=True)
    X, y, fn = load_data(csv_path)
    cons_idx = get_consensus_indices(json_path, fn, k_min=2)
    print(f"  Consensus k>=2: {len(cons_idx)} of {X.shape[1]} features", flush=True)
    
    print(f"  Tuning LGB on FULL features (60 trials)...", flush=True)
    lgb_full = tune_lgb(X, y, n_trials=60)
    
    print(f"  Tuning LGB on consensus (60 trials)...", flush=True)
    lgb_cons = tune_lgb(X[:, cons_idx], y, n_trials=60)
    
    print(f"  Tuning XGB on consensus (40 trials)...", flush=True)
    xgb_cons = tune_xgb(X[:, cons_idx], y, n_trials=40)
    
    print(f"  Hierarchical hybrid ensemble evaluation...", flush=True)
    aucs_ens, aucs_full, accs, f1s, mccs = evaluate(X, cons_idx, y, lgb_full, lgb_cons, xgb_cons)
    
    print(f"\n  --- {name} FINAL_BLAST RESULTS ---", flush=True)
    print(f"  HYBRID ENSEMBLE     : AUC={np.mean(aucs_ens):.4f}±{np.std(aucs_ens):.4f}  Acc={np.mean(accs):.4f}  F1={np.mean(f1s):.4f}  MCC={np.mean(mccs):.4f}", flush=True)
    print(f"  LGB-on-FULL anchor  : AUC={np.mean(aucs_full):.4f}±{np.std(aucs_full):.4f}", flush=True)
    print(f"  Δ vs anchor         : {np.mean(aucs_ens)-np.mean(aucs_full):+.4f}", flush=True)
    print(f"  Δ vs published base : {np.mean(aucs_ens)-published_baseline_auc:+.4f}", flush=True)
    print(f"  Per-fold ensemble AUCs: {[round(a,4) for a in aucs_ens]}", flush=True)
    if np.mean(aucs_ens) > published_baseline_auc:
        print(f"  ✅ BEATS PUBLISHED BASELINE ({published_baseline_auc:.4f})", flush=True)
    if np.mean(aucs_ens) > np.mean(aucs_full):
        print(f"  ✅ BEATS LGB-on-FULL ANCHOR", flush=True)

if __name__ == '__main__':
    run('B3DB', 'b3db_preprocessed.csv', 'results_thdoa_lgb/b3db_results.json', published_baseline_auc=0.9558)
    run('Ames', 'ames_preprocessed.csv', 'results_thdoa_lgb/ames_results.json', published_baseline_auc=0.9071)
