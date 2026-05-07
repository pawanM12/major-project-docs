import numpy as np, pandas as pd, json, os, time, warnings
warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                              matthews_corrcoef, confusion_matrix, precision_score)
from lightgbm import LGBMClassifier

CFG = {
    'thdoa_agents':20,'thdoa_iters':30,'thdoa_r':0.1,'thdoa_cooling':0.99,
    'n_swarms':3,'wolves_per_swarm':7,'camgwo_iters':30,
    'exchange_every':10,'obl_every':5,'obl_rate':0.3,
    'fitness_trees':10,'fitness_depth':6,'fitness_cv':3,
    'lgb_trees':500,'lgb_depth':6,'lr':0.05,
    'alpha':0.9,'n_runs':10,'seed_base':42,'output_dir':'results_thdoa_lgb',
}

def prefilter(X,y):
    mi=mutual_info_classif(X,y,random_state=42)
    corr=np.corrcoef(X.T); keep=np.ones(X.shape[1],dtype=bool)
    order=np.argsort(mi)[::-1]
    for i_pos,i in enumerate(order):
        if not keep[i]: continue
        for j in order[i_pos+1:]:
            if not keep[j]: continue
            if abs(corr[i,j])>0.90: keep[j]=False
    X_pre=X[:,keep]; mi_pre=mi[keep]
    return X_pre,np.where(keep)[0],mi_pre/(mi_pre.max()+1e-8)

def fitness_rf(mask,X,y):
    if np.sum(mask)==0: return 1.0
    X_sel=X[:,mask==1]
    rf=RandomForestClassifier(CFG['fitness_trees'],max_depth=CFG['fitness_depth'],
        class_weight='balanced',n_jobs=-1,random_state=np.random.randint(10000))
    cv=StratifiedKFold(CFG['fitness_cv'],shuffle=True,random_state=np.random.randint(10000))
    auc=np.mean(cross_val_score(rf,X_sel,y,cv=cv,scoring='roc_auc'))
    return CFG['alpha']*(1-auc)+(1-CFG['alpha'])*(np.sum(mask)/len(mask))

def binarize(p):
    return (np.random.rand(len(p))<np.abs(np.tanh(p-0.5))).astype(int)

def sine_init(n,d,mi):
    A=np.zeros((n,d)); x=np.random.rand()
    for i in range(n):
        s=np.zeros(d)
        for j in range(d): x=np.abs(np.sin(np.pi*x)); s[j]=x
        A[i]=s*(0.3+0.7*mi)
    return np.clip(A,0,1)

def thdoa(X,y,mi):
    d=X.shape[1]; agents=sine_init(CFG['thdoa_agents'],d,mi)
    fits=np.array([fitness_rf(binarize(a),X,y) for a in agents])
    best=agents[fits.argmin()].copy(); bf=fits.min(); r=CFG['thdoa_r']
    for t in range(CFG['thdoa_iters']):
        new=agents.copy()
        for i in range(CFG['thdoa_agents']):
            nb_pool=[j for j in range(CFG['thdoa_agents']) if j!=i]
            nb=np.random.choice(nb_pool,min(3,len(nb_pool)),replace=False)
            new[i]=np.clip(agents[i]+r*(agents[nb].mean(0)-agents[i]),0,1)
        r*=CFG['thdoa_cooling']
        nf=np.array([fitness_rf(binarize(a),X,y) for a in new])
        better=nf<fits; agents[better]=new[better]; fits[better]=nf[better]
        if fits.min()<bf: best=agents[fits.argmin()].copy(); bf=fits.min()
        if (t+1)%10==0:
            freq=np.mean(np.array([binarize(a) for a in agents]),axis=0)
            comb=0.5*(freq/(freq.max()+1e-8))+0.5*mi
            agents[:,comb<np.percentile(comb,20)]*=0.5
            print(f"    THDOA {t+1}/{CFG['thdoa_iters']} fit={bf:.4f} feat={binarize(best).sum()}")
    return best

def camgwo(X,y,warm,mi):
    d=X.shape[1]; wp=CFG['wolves_per_swarm']
    s0=np.clip(np.tile(warm,(wp,1))+np.random.normal(0,.05,(wp,d)),0,1)
    s1=sine_init(wp,d,mi)
    s2=np.clip(np.tile(1-warm,(wp,1))+np.random.normal(0,.05,(wp,d)),0,1)
    swarms=[s0,s1,s2]; gbest=warm.copy(); gfit=fitness_rf(binarize(warm),X,y)
    for t in range(CFG['camgwo_iters']):
        a_c=2*np.cos(np.pi*t/(2*CFG['camgwo_iters'])); sb=[]
        for s in range(CFG['n_swarms']):
            fits=np.array([fitness_rf(binarize(w),X,y) for w in swarms[s]])
            idx=np.argsort(fits)
            aw=swarms[s][idx[0]]; bw=swarms[s][idx[min(1,len(idx)-1)]]; dw=swarms[s][idx[min(2,len(idx)-1)]]
            new_s=[]
            for w in swarms[s]:
                nw=np.zeros(d)
                for ldr in [aw,bw,dw]:
                    r1=np.random.rand(d); r2=np.random.rand(d)
                    nw+=ldr-(2*a_c*r1-a_c)*np.abs(2*r2*ldr-w)
                new_s.append(np.clip(nw/3,0,1))
            swarms[s]=np.array(new_s); sb.append(aw.copy())
            if fits[idx[0]]<gfit: gbest=aw.copy(); gfit=fits[idx[0]]
        if (t+1)%CFG['obl_every']==0:
            for s in range(CFG['n_swarms']):
                fits=np.array([fitness_rf(binarize(w),X,y) for w in swarms[s]])
                for i in np.argsort(fits)[::-1][:max(1,int(wp*CFG['obl_rate']))]:
                    c=np.clip(swarms[s][i]+np.random.rand(d)*(1-2*swarms[s][i]),0,1)
                    if fitness_rf(binarize(c),X,y)<fits[i]: swarms[s][i]=c
        if (t+1)%CFG['exchange_every']==0:
            for s in range(CFG['n_swarms']):
                fits=np.array([fitness_rf(binarize(w),X,y) for w in swarms[s]])
                swarms[s][fits.argmax()]=sb[(s+1)%CFG['n_swarms']].copy()
        if (t+1)%10==0:
            print(f"    CAMGWO {t+1}/{CFG['camgwo_iters']} fit={gfit:.4f} feat={binarize(gbest).sum()}")
    return gbest

def evaluate_lgb(mask,X,y,orig,cols,run_id):
    X_sel=X[:,mask==1]
    sel_n=[cols[orig[i]] for i in np.where(mask==1)[0] if i<len(orig)]
    X_tr,X_te,y_tr,y_te=train_test_split(X_sel,y,test_size=0.2,stratify=y,random_state=CFG['seed_base']+run_id)
    ratio=sum(y_tr==0)/(sum(y_tr==1)+1e-6)
    lgb=LGBMClassifier(n_estimators=CFG['lgb_trees'],max_depth=CFG['lgb_depth'],
        learning_rate=CFG['lr'],scale_pos_weight=ratio,subsample=0.8,
        colsample_bytree=0.8,min_child_samples=20,n_jobs=-1,random_state=42,verbosity=-1)
    lgb.fit(X_tr,y_tr); yp=lgb.predict(X_te); ypr=lgb.predict_proba(X_te)[:,1]
    try: tn,fp,fn,tp=confusion_matrix(y_te,yp).ravel()
    except: tn=fp=fn=tp=0
    return {
        'accuracy':round(float(np.mean(yp==y_te)),4),
        'auc':round(float(roc_auc_score(y_te,ypr)),4),
        'sensitivity':round(float(tp/(tp+fn+1e-10)),4),
        'specificity':round(float(tn/(tn+fp+1e-10)),4),
        'precision':round(float(precision_score(y_te,yp,zero_division=0)),4),
        'f1':round(float(f1_score(y_te,yp,zero_division=0)),4),
        'mcc':round(float(matthews_corrcoef(y_te,yp)),4),
        'n_features':int(np.sum(mask)),'sel_names':sel_n,
    }

def run_dataset(name,csv_path,base_auc,base_acc):
    print(f"\n{'='*60}\n  {name} — RF-AUC fitness + LGB eval\n  Baseline: AUC={base_auc} Acc={base_acc}\n{'='*60}")
    df=pd.read_csv(csv_path); y=df['active'].values.astype(int)
    df=df.drop(columns=['active']).select_dtypes(include=[np.number])
    df=df.fillna(df.median()).loc[:,df.var()>0]
    X=MinMaxScaler().fit_transform(df.values); cols=list(df.columns)
    print(f"  {X.shape[0]} compounds | {X.shape[1]} features\n  Classes: {np.bincount(y)}")
    print(f"\n  Pre-filtering...")
    X_pre,orig,mi=prefilter(X,y)
    print(f"  Search space: {X_pre.shape[1]} features")
    os.makedirs(CFG['output_dir'],exist_ok=True); results=[]
    for run_id in range(CFG['n_runs']):
        np.random.seed(CFG['seed_base']+run_id); t0=time.time()
        print(f"\n  ── Run {run_id+1}/{CFG['n_runs']} ──────────────────────")
        print(f"  [Stage 1] THDOA...")
        warm=thdoa(X_pre,y,mi)
        print(f"  [Stage 2] CAMGWO...")
        best=camgwo(X_pre,y,warm,mi)
        mask=binarize(best)
        print(f"  [Eval] LightGBM...")
        m=evaluate_lgb(mask,X_pre,y,orig,cols,run_id); results.append(m)
        beats=m['auc']>base_auc and m['accuracy']>base_acc
        print(f"\n  Features:{m['n_features']}  AUC:{m['auc']:.4f}(base:{base_auc})  Acc:{m['accuracy']:.4f}(base:{base_acc})  F1:{m['f1']:.4f}  MCC:{m['mcc']:.4f}  Time:{time.time()-t0:.0f}s")
        print(f"  {'✅ BEATS BASELINE ON BOTH' if beats else ('✅ AUC' if m['auc']>base_auc else '') + (' ✅ Acc' if m['accuracy']>base_acc else '') or '❌ Not beating yet'}")
        json.dump(results,open(f"{CFG['output_dir']}/{name.lower()}_checkpoint.json",'w'),indent=2)
        print(f"  [Checkpoint {run_id+1}/{CFG['n_runs']}]")
    aucs=[r['auc'] for r in results]; accs=[r['accuracy'] for r in results]
    f1s=[r['f1'] for r in results]; mccs=[r['mcc'] for r in results]; nf=[r['n_features'] for r in results]
    print(f"\n{'='*60}\n  SUMMARY — {name}\n{'='*60}")
    for lbl,vals in [('Accuracy',accs),('AUC',aucs),('F1',f1s),('MCC',mccs)]:
        print(f"  {lbl:<12} Mean:{np.mean(vals):.4f}  Std:{np.std(vals):.4f}  Best:{max(vals):.4f}")
    print(f"  Features   Mean:{np.mean(nf):.1f}  Reduction:{(1-np.mean(nf)/X.shape[1])*100:.1f}%")
    print(f"  Baseline:  AUC={base_auc}  Acc={base_acc}")
    beats_mean=np.mean(aucs)>base_auc and np.mean(accs)>base_acc
    print(f"  {'✅ MEAN BEATS BASELINE' if beats_mean else '❌ Mean does not beat baseline'}")
    if beats_mean:
        print(f"  AUC:{np.mean(aucs):.4f}({(np.mean(aucs)-base_auc)*100:+.2f}%)  Acc:{np.mean(accs):.4f}({(np.mean(accs)-base_acc)*100:+.2f}%)")
    summary={'dataset':name,'n_runs':CFG['n_runs'],
        'auc_mean':round(float(np.mean(aucs)),4),'auc_std':round(float(np.std(aucs)),4),'auc_best':round(float(max(aucs)),4),
        'acc_mean':round(float(np.mean(accs)),4),'acc_std':round(float(np.std(accs)),4),'acc_best':round(float(max(accs)),4),
        'f1_mean':round(float(np.mean(f1s)),4),'f1_std':round(float(np.std(f1s)),4),'f1_best':round(float(max(f1s)),4),
        'mcc_mean':round(float(np.mean(mccs)),4),'mcc_std':round(float(np.std(mccs)),4),
        'feat_mean':round(float(np.mean(nf)),2),'feat_std':round(float(np.std(nf)),2),
        'reduction_pct':round((1-np.mean(nf)/X.shape[1])*100,2),'runs':results}
    json.dump(summary,open(f"{CFG['output_dir']}/{name.lower()}_results.json",'w'),indent=2)
    print(f"  Saved: {CFG['output_dir']}/{name.lower()}_results.json")
    return summary

print("="*60)
print("  THDOA-CAMGWO: RF-AUC fitness + LightGBM evaluation")
print(f"  Runs={CFG['n_runs']} | THDOA={CFG['thdoa_iters']}i | CAMGWO={CFG['camgwo_iters']}i")
print("="*60)
run_dataset('B3DB','b3db_preprocessed.csv',0.9631,0.8960)
run_dataset('Ames','ames_preprocessed.csv',0.8998,0.8209)
