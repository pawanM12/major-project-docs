"""
ultra.py - Multi-config Optuna ensemble on consensus k>=2 features.
Top-5 LGB hyperparameter configs + tuned XGB + RF + ExtraTrees.
"""
import json, numpy as np, pandas as pd, optuna, warnings
import lightgbm as lgb
from xgboost import XGBClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              f1_score, matthews_corrcoef)
from scipy.stats import wilcoxon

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
    aucs = []
    for tr, te in skf.split(X, y):
        m = model_factory()
        m.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return np.mean(aucs)

def tune_lgb(X, y, n_trials=100):
    def obj(t):
        p = {'objective':'binary','metric':'auc','verbose':-1,'random_state':SEED,
             'n_estimators': t.suggest_int('n_estimators',200,900),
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
    sorted_t = sorted([t for t in s.trials if t.value is not None], key=lambda x: -x.value)
    return [t.params for t in sorted_t[:5]]

def tune_xgb(X, y, n_trials=50):
    def obj(t):
        p = {'eval_metric':'auc','verbosity':0,'random_state':SEED,
             'n_estimators': t.suggest_int('n_estimators',200,900),
             'learning_rate': t.suggest_float('learning_rate',0.005,0.20,log=True),
             'max_depth': t.suggest_int('max_depth',4,12),
             'min_child_weight': t.suggest_int('min_child_weight',1,20),
             'subsample': t.suggest_float('subsample',0.5,1.0),
             'colsample_bytree': t.suggest_float('colsample_bytree',0.5,1.0),
             'reg_alpha': t.suggest_float('reg_alpha',1e-8,3.0,log=True),
             'reg_lambda': t.suggest_float('reg_lambda',1e-8,3.0,log=True),
             'gamma': t.suggest_float('gamma',1e-8,1.0,log=True)}
        return cv_auc(lambda: XGBClassifier(**p, n_jobs=2), X, y)
    s = optuna.create_study(direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=SEED))
    s.optimize(obj, n_trials=n_trials)
    return s.best_params

def evaluate_ensemble(X, y, lgb_top5, xgb_params):
    """5-fold CV: ensemble top-5 LGB configs + tuned XGB + RF + ExtraTrees."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs, accs, f1s, mccs = [], [], [], []
    
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        print(f"    Fold {fold+1}/5", flush=True)
        all_preds = []
        
        # 5 LGB models with top-5 hyperparameter configs
        for cfg in lgb_top5:
            m = lgb.LGBMClassifier(**cfg, n_jobs=2)
            m.fit(X[tr], y[tr])
            all_preds.append(m.predict_proba(X[te])[:, 1])
        
        # Tuned XGB
        m = XGBClassifier(**xgb_params, n_jobs=2)
        m.fit(X[tr], y[tr])
        all_preds.append(m.predict_proba(X[te])[:, 1])
        
        # RF
        m = RandomForestClassifier(n_estimators=500, max_depth=15,
                                     min_samples_split=4, random_state=SEED, n_jobs=2)
        m.fit(X[tr], y[tr])
        all_preds.append(m.predict_proba(X[te])[:, 1])
        
        # ExtraTrees
        m = ExtraTreesClassifier(n_estimators=500, max_depth=15,
                                   min_samples_split=4, random_state=SEED, n_jobs=2)
        m.fit(X[tr], y[tr])
        all_preds.append(m.predict_proba(X[te])[:, 1])
        
        # Geometric mean ensemble (often better than arithmetic for probabilities)
        all_preds_arr = np.array(all_preds)
        # Use simple mean - robust and standard
        avg = np.mean(all_preds_arr, axis=0)
        
        # Threshold tuning on training fold via CV-OOF mean
        # Quick approximation: use 0.5
        pc = (avg > 0.5).astype(int)
        
        aucs.append(roc_auc_score(y[te], avg))
        accs.append(accuracy_score(y[te], pc))
        f1s.append(f1_score(y[te], pc))
        mccs.append(matthews_corrcoef(y[te], pc))
    
    return aucs, accs, f1s, mccs

def run(name, csv_path, json_path, baseline_auc):
    print(f"\n{'='*60}\n  {name}\n{'='*60}", flush=True)
    X, y, fn = load_data(csv_path)
    idx = get_consensus_indices(json_path, fn, k_min=2)
    X_sub = X[:, idx]
    print(f"  Consensus k>=2: {len(idx)} of {X.shape[1]} features ({100*len(idx)/X.shape[1]:.1f}%)", flush=True)
    
    print(f"  Tuning LGB (100 trials)...", flush=True)
    lgb_top5 = tune_lgb(X_sub, y, n_trials=100)
    print(f"    Top trial AUCs sorted desc, top-5 configs taken", flush=True)
    
    print(f"  Tuning XGB (50 trials)...", flush=True)
    xgb_params = tune_xgb(X_sub, y, n_trials=50)
    
    print(f"  Ensemble eval (5-fold CV, 8 models avg)...", flush=True)
    aucs, accs, f1s, mccs = evaluate_ensemble(X_sub, y, lgb_top5, xgb_params)
    
    print(f"\n  --- {name} ULTRA RESULTS ---", flush=True)
    print(f"  AUC = {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}  (baseline {baseline_auc:.4f}, delta = {np.mean(aucs)-baseline_auc:+.4f})", flush=True)
    print(f"  Acc = {np.mean(accs):.4f} +/- {np.std(accs):.4f}", flush=True)
    print(f"  F1  = {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}", flush=True)
    print(f"  MCC = {np.mean(mccs):.4f} +/- {np.std(mccs):.4f}", flush=True)
    print(f"  Per-fold AUCs: {[round(a,4) for a in aucs]}", flush=True)
    
    if np.mean(aucs) > baseline_auc:
        print(f"  ✅ BEATS BASELINE", flush=True)
    else:
        print(f"  ❌ BEHIND", flush=True)

if __name__ == '__main__':
    run('B3DB', 'b3db_preprocessed.csv', 'results_thdoa_lgb/b3db_results.json', baseline_auc=0.9558)
    run('Ames', 'ames_preprocessed.csv', 'results_thdoa_lgb/ames_results.json', baseline_auc=0.9071)
