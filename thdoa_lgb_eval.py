"""
THDOA-CAMGWO with LightGBM evaluation
Loads existing checkpoint, re-evaluates selected features with LGB
Run: /Users/moodambailpawan/miniconda3/bin/python3 thdoa_lgb_eval.py
"""
import numpy as np, pandas as pd, json, warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                              matthews_corrcoef, confusion_matrix, precision_score)
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

def evaluate_with_lgb(feat_names, csv_path, label_col, run_id, seed=42):
    df  = pd.read_csv(csv_path)
    y   = df[label_col].values.astype(int)
    df  = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    df  = df.fillna(df.median()).loc[:, df.var()>0]
    X   = MinMaxScaler().fit_transform(df.values)
    cols= list(df.columns)

    # Get selected feature indices
    feat_idx = [cols.index(f) for f in feat_names if f in cols]
    X_sel    = X[:, feat_idx]

    tr,te = train_test_split(np.arange(len(y)), test_size=0.2,
                              stratify=y, random_state=seed+run_id)
    y_tr=y[tr]; y_te=y[te]
    ratio = sum(y_tr==0)/(sum(y_tr==1)+1e-6)

    # LightGBM
    lgb = LGBMClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
        scale_pos_weight=ratio, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20, n_jobs=-1, random_state=42, verbosity=-1)
    lgb.fit(X_sel[tr], y_tr)
    yp  = lgb.predict(X_sel[te])
    ypr = lgb.predict_proba(X_sel[te])[:,1]

    # RF for comparison
    try:
        k=min(5,np.bincount(y_tr).min()-1)
        from imblearn.over_sampling import SMOTE
        X_b,y_b=SMOTE(random_state=seed+run_id,k_neighbors=k).fit_resample(X_sel[tr],y_tr)
    except: X_b,y_b=X_sel[tr],y_tr
    rf=RandomForestClassifier(100,n_jobs=-1,random_state=42)
    rf.fit(X_b,y_b)
    ypr_rf=rf.predict_proba(X_sel[te])[:,1]

    try: tn,fp,fn,tp=confusion_matrix(y_te,yp).ravel()
    except: tn=fp=fn=tp=0

    return {
        'lgb_auc' : round(roc_auc_score(y_te,ypr),4),
        'lgb_acc' : round(accuracy_score(y_te,yp),4),
        'lgb_f1'  : round(f1_score(y_te,yp,zero_division=0),4),
        'lgb_mcc' : round(matthews_corrcoef(y_te,yp),4),
        'lgb_sens': round(tp/(tp+fn+1e-10),4),
        'lgb_spec': round(tn/(tn+fp+1e-10),4),
        'lgb_prec': round(precision_score(y_te,yp,zero_division=0),4),
        'rf_auc'  : round(roc_auc_score(y_te,ypr_rf),4),
        'rf_acc'  : round(accuracy_score(y_te,rf.predict(X_sel[te])),4),
        'n_features': len(feat_idx),
    }

for dataset, csv_path in [('B3DB','b3db_preprocessed.csv'),
                            ('Ames','ames_preprocessed.csv')]:
    ckpt_path = f'results_smote/{dataset.lower()}_checkpoint.json'
    try:
        ckpt = json.load(open(ckpt_path))
        runs = ckpt['runs']
    except:
        print(f"Checkpoint not found: {ckpt_path}")
        continue

    print(f"\n{'='*60}")
    print(f"  {dataset} — THDOA-CAMGWO features + LightGBM evaluation")
    print(f"{'='*60}")
    print(f"  {'Run':<6} {'LGB AUC':>9} {'LGB Acc':>9} {'RF AUC':>9} {'RF Acc':>9} {'Feats':>7}")
    print(f"  {'-'*52}")

    lgb_aucs=[]; lgb_accs=[]; rf_aucs=[]; rf_accs=[]; nfeats=[]

    for i, r in enumerate(runs):
        feats = r.get('selected_features', [])
        if not feats:
            print(f"  Run {i+1}: no features found"); continue
        m = evaluate_with_lgb(feats, csv_path, 'active', i)
        lgb_aucs.append(m['lgb_auc']); lgb_accs.append(m['lgb_acc'])
        rf_aucs.append(m['rf_auc']);   rf_accs.append(m['rf_acc'])
        nfeats.append(m['n_features'])
        better = '✅' if m['lgb_auc']>m['rf_auc'] and m['lgb_acc']>m['rf_acc'] else ''
        print(f"  Run {i+1:<3} {m['lgb_auc']:>9.4f} {m['lgb_acc']:>9.4f} "
              f"{m['rf_auc']:>9.4f} {m['rf_acc']:>9.4f} {m['n_features']:>7}  {better}")

    if lgb_aucs:
        print(f"  {'-'*52}")
        print(f"  {'Mean':<6} {np.mean(lgb_aucs):>9.4f} {np.mean(lgb_accs):>9.4f} "
              f"{np.mean(rf_aucs):>9.4f} {np.mean(rf_accs):>9.4f} {np.mean(nfeats):>7.1f}")
        print(f"  {'Std':<6} {np.std(lgb_aucs):>9.4f} {np.std(lgb_accs):>9.4f} "
              f"{np.std(rf_aucs):>9.4f} {np.std(rf_accs):>9.4f}")
        print(f"  {'Best':<6} {max(lgb_aucs):>9.4f} {max(lgb_accs):>9.4f}")
        print(f"\n  LGB vs RF improvement:")
        print(f"    AUC: {np.mean(lgb_aucs):.4f} vs {np.mean(rf_aucs):.4f} "
              f"({(np.mean(lgb_aucs)-np.mean(rf_aucs))*100:+.2f}%)")
        print(f"    Acc: {np.mean(lgb_accs):.4f} vs {np.mean(rf_accs):.4f} "
              f"({(np.mean(lgb_accs)-np.mean(rf_accs))*100:+.2f}%)")
        base_auc = 0.9631 if dataset=='B3DB' else 0.8998
        base_acc = 0.8960 if dataset=='B3DB' else 0.8209
        print(f"\n  vs No Selection baseline (AUC={base_auc}, Acc={base_acc}):")
        beats_both = np.mean(lgb_aucs)>base_auc and np.mean(lgb_accs)>base_acc
        print(f"    AUC: {np.mean(lgb_aucs):.4f} ({(np.mean(lgb_aucs)-base_auc)*100:+.2f}%)")
        print(f"    Acc: {np.mean(lgb_accs):.4f} ({(np.mean(lgb_accs)-base_acc)*100:+.2f}%)")
        print(f"    {'✅ BEATS BASELINE ON BOTH' if beats_both else '❌ Does not beat baseline'}")