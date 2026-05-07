import numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

print("Loading B3DB...")
df   = pd.read_csv('b3db_preprocessed.csv')
y    = df['active'].values.astype(int)
df   = df.drop(columns=['active']).select_dtypes(include=[np.number])
df   = df.fillna(df.median()).loc[:, df.var()>0]
X    = MinMaxScaler().fit_transform(df.values)
print(f"  {X.shape[0]} compounds | {X.shape[1]} features")
print(f"  Classes: {np.bincount(y)}")

tr,te = train_test_split(np.arange(len(y)),test_size=0.2,stratify=y,random_state=42)
y_tr=y[tr]; y_te=y[te]
ratio = sum(y_tr==0)/sum(y_tr==1)
X_b,y_b = SMOTE(random_state=42,k_neighbors=5).fit_resample(X[tr],y_tr)

def ev(name,yp,ypr,feats):
    auc=roc_auc_score(y_te,ypr); acc=accuracy_score(y_te,yp)
    f1=f1_score(y_te,yp,zero_division=0); mcc=matthews_corrcoef(y_te,yp)
    print(f"  {name:<35} AUC={auc:.4f} Acc={acc:.4f} F1={f1:.4f} MCC={mcc:.4f}")
    return auc,acc

print("\n"+"="*70)
print("TESTING ON REAL B3DB DATA")
print("="*70)

print("\n1. RF + all 1328 features (baseline):")
t=time.time()
rf=RandomForestClassifier(100,n_jobs=-1,random_state=42)
rf.fit(X_b,y_b)
auc_rf,acc_rf=ev("RF+all",rf.predict(X[te]),rf.predict_proba(X[te])[:,1],X.shape[1])
print(f"   Time: {time.time()-t:.0f}s")

print("\n2. LightGBM + all 1328 features:")
t=time.time()
lgb=LGBMClassifier(n_estimators=500,max_depth=6,learning_rate=0.05,
    scale_pos_weight=ratio,subsample=0.8,colsample_bytree=0.8,
    min_child_samples=20,n_jobs=-1,random_state=42,verbosity=-1)
lgb.fit(X[tr],y_tr)
auc_lgb,acc_lgb=ev("LGB+all",lgb.predict(X[te]),lgb.predict_proba(X[te])[:,1],X.shape[1])
print(f"   Time: {time.time()-t:.0f}s")
if auc_lgb>auc_rf and acc_lgb>acc_rf:
    print("   ✅ LGB beats RF on BOTH metrics!")

print("\n3. XGBoost + all 1328 features:")
t=time.time()
xgb=XGBClassifier(n_estimators=500,max_depth=6,learning_rate=0.05,
    scale_pos_weight=ratio,subsample=0.8,colsample_bytree=0.8,
    min_child_weight=5,n_jobs=-1,random_state=42,verbosity=0)
xgb.fit(X[tr],y_tr)
auc_xgb,acc_xgb=ev("XGB+all",xgb.predict(X[te]),xgb.predict_proba(X[te])[:,1],X.shape[1])
print(f"   Time: {time.time()-t:.0f}s")

print("\n4. Ensemble RF+XGB+LGB + all features:")
p=(rf.predict_proba(X[te])[:,1]+xgb.predict_proba(X[te])[:,1]+lgb.predict_proba(X[te])[:,1])/3
auc_ens,acc_ens=ev("ENS+all",(p>0.5).astype(int),p,X.shape[1])
if auc_ens>auc_rf and acc_ens>acc_rf:
    print("   ✅ Ensemble beats RF on BOTH metrics!")

print("\n5. LGB + top 50 MI-selected features:")
mi=mutual_info_classif(X[tr],y_tr,random_state=42)
top50=np.argsort(mi)[::-1][:50]
lgb2=LGBMClassifier(n_estimators=500,max_depth=6,learning_rate=0.05,
    scale_pos_weight=ratio,n_jobs=-1,random_state=42,verbosity=-1)
lgb2.fit(X[tr][:,top50],y_tr)
auc_l2,acc_l2=ev("LGB+50sel",lgb2.predict(X[te][:,top50]),lgb2.predict_proba(X[te][:,top50])[:,1],50)
if auc_l2>auc_rf and acc_l2>acc_rf:
    print("   ✅ LGB+selected beats RF+all on BOTH!")

print(f"\n{'='*70}")
print(f"SUMMARY — Baseline: AUC={auc_rf:.4f}  Acc={acc_rf:.4f}")
print(f"{'='*70}")
for name,(auc,acc) in [("LGB+all",(auc_lgb,acc_lgb)),("XGB+all",(auc_xgb,acc_xgb)),
    ("ENS+all",(auc_ens,acc_ens)),("LGB+50sel",(auc_l2,acc_l2))]:
    both=auc>auc_rf and acc>acc_rf
    print(f"  {name:<20} AUC:{auc:.4f}({auc-auc_rf:+.4f}) Acc:{acc:.4f}({acc-acc_rf:+.4f}) {'✅ BEATS ALL' if both else ''}")