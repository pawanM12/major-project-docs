"""
Fair Feature Selection Comparison — IEEE CORRECT VERSION
RFE removed (too slow on 1328 features)
Metaheuristics: GWO, PSO, WOA, HHO — 5 independent runs each
"""

import numpy as np
import pandas as pd
import json, os, time, warnings
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                      train_test_split)
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif, SelectKBest, chi2
from sklearn.metrics import (roc_auc_score, f1_score, matthews_corrcoef,
                              confusion_matrix, precision_score)
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

N_RUNS      = 5
SEED_BASE   = 42
OUTPUT_DIR  = 'results_fs_comparison'
ALPHA       = 0.9
CV_FOLDS    = 5
N_META_ITER = 30
N_META_POP  = 20


def load_and_preprocess(csv_path, label_col='active'):
    df = pd.read_csv(csv_path)
    y  = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col])
    df = df.select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df) * 0.8))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    X  = MinMaxScaler().fit_transform(df.values)
    print(f"  Loaded: {X.shape[0]} compounds, {X.shape[1]} features")
    print(f"  Class balance: {np.bincount(y)} (pos={np.mean(y)*100:.1f}%)")
    return X, y


def apply_smote(X_tr, y_tr, random_state=42):
    try:
        k = min(5, np.bincount(y_tr).min() - 1)
        if k < 1:
            return X_tr, y_tr
        sm = SMOTE(random_state=random_state, k_neighbors=k)
        return sm.fit_resample(X_tr, y_tr)
    except Exception:
        return X_tr, y_tr


def compute_metrics(y_true, y_pred, y_prob):
    m = {}
    m['accuracy'] = round(float(np.mean(y_pred == y_true)), 4)
    try:
        m['auc'] = round(float(roc_auc_score(y_true, y_prob)), 4)
    except Exception:
        m['auc'] = None
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        m['sensitivity'] = round(float(tp / (tp + fn + 1e-10)), 4)
        m['specificity'] = round(float(tn / (tn + fp + 1e-10)), 4)
        m['precision']   = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
        m['f1']          = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
        m['mcc']         = round(float(matthews_corrcoef(y_true, y_pred)), 4)
    except Exception:
        m['sensitivity'] = m['specificity'] = None
        m['precision']   = m['f1'] = m['mcc'] = None
    return m


def fmt(v):
    return f"{v:.4f}" if v is not None else "N/A"


def evaluate_single_mask(mask, X, y, run_id, seed_base=SEED_BASE):
    if np.sum(mask) == 0:
        return None
    X_sel = X[:, mask == 1]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y, test_size=0.2, stratify=y,
        random_state=seed_base + run_id)
    X_tr_b, y_tr_b = apply_smote(X_tr, y_tr, seed_base + run_id)
    rf  = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr_b, y_tr_b)
    yp  = rf.predict(X_te)
    ypr = rf.predict_proba(X_te)[:, 1]
    m   = compute_metrics(y_te, yp, ypr)
    m['n_features'] = int(np.sum(mask))
    return m


def aggregate_runs(all_metrics):
    result = {}
    nf = [m['n_features'] for m in all_metrics if m]
    result['n_features_mean'] = round(np.mean(nf), 1) if nf else None
    result['n_features_std']  = round(np.std(nf),  1) if nf else None
    for key in ['accuracy', 'auc', 'sensitivity', 'specificity',
                'precision', 'f1', 'mcc']:
        vals = [m[key] for m in all_metrics if m and m.get(key) is not None]
        if vals:
            result[f'{key}_mean'] = round(np.mean(vals), 4)
            result[f'{key}_std']  = round(np.std(vals),  4)
            result[f'{key}_best'] = round(np.max(vals),  4)
        else:
            result[f'{key}_mean'] = result[f'{key}_std'] = result[f'{key}_best'] = None
    return result


def fitness_knn(mask, X, y):
    if np.sum(mask) == 0:
        return 1.0
    X_sel = X[:, mask == 1]
    clf   = KNeighborsClassifier(n_neighbors=5)
    cv    = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                             random_state=np.random.randint(10000))
    acc   = np.mean(cross_val_score(clf, X_sel, y, cv=cv))
    return ALPHA * (1 - acc) + (1 - ALPHA) * (np.sum(mask) / len(mask))


def binarize(position):
    transfer = np.abs(np.tanh(position - 0.5))
    return (np.random.rand(len(position)) < transfer).astype(int)


def run_gwo_once(X, y, seed):
    np.random.seed(seed)
    d      = X.shape[1]
    wolves = np.random.rand(N_META_POP, d)
    gbest  = wolves[0].copy()
    gfit   = 1.0
    for t in range(N_META_ITER):
        a    = 2 - t * (2 / N_META_ITER)
        fits = np.array([fitness_knn(binarize(w), X, y) for w in wolves])
        idx  = np.argsort(fits)
        aw, bw, dw = wolves[idx[0]], wolves[idx[1]], wolves[idx[2]]
        if fits[idx[0]] < gfit:
            gbest = wolves[idx[0]].copy()
            gfit  = fits[idx[0]]
        new = []
        for wolf in wolves:
            np_ = np.zeros(d)
            for leader in [aw, bw, dw]:
                r1  = np.random.rand(d)
                r2  = np.random.rand(d)
                A   = 2 * a * r1 - a
                C   = 2 * r2
                D   = np.abs(C * leader - wolf)
                np_ += leader - A * D
            new.append(np.clip(np_ / 3, 0, 1))
        wolves = np.array(new)
        if (t + 1) % 10 == 0:
            print(f"      GWO {t+1}/{N_META_ITER} "
                  f"fit={gfit:.4f} feat={np.sum(binarize(gbest))}")
    return binarize(gbest)


def run_pso_once(X, y, seed):
    np.random.seed(seed)
    d   = X.shape[1]
    pos = np.random.rand(N_META_POP, d)
    vel = np.random.rand(N_META_POP, d) * 0.1
    pb  = pos.copy()
    pf  = np.array([fitness_knn(binarize(p), X, y) for p in pos])
    gi  = np.argmin(pf)
    gp  = pb[gi].copy()
    gf  = pf[gi]
    for t in range(N_META_ITER):
        for i in range(N_META_POP):
            r1, r2 = np.random.rand(d), np.random.rand(d)
            vel[i] = (0.7 * vel[i]
                      + 1.5 * r1 * (pb[i] - pos[i])
                      + 1.5 * r2 * (gp - pos[i]))
            pos[i] = np.clip(pos[i] + vel[i], 0, 1)
            f = fitness_knn(binarize(pos[i]), X, y)
            if f < pf[i]:
                pb[i] = pos[i].copy()
                pf[i] = f
                if f < gf:
                    gp = pos[i].copy()
                    gf = f
        if (t + 1) % 10 == 0:
            print(f"      PSO {t+1}/{N_META_ITER} "
                  f"fit={gf:.4f} feat={np.sum(binarize(gp))}")
    return binarize(gp)


def run_woa_once(X, y, seed):
    np.random.seed(seed)
    d      = X.shape[1]
    whales = np.random.rand(N_META_POP, d)
    fits   = np.array([fitness_knn(binarize(w), X, y) for w in whales])
    best   = whales[np.argmin(fits)].copy()
    bfit   = fits.min()
    for t in range(N_META_ITER):
        a = 2 - t * (2 / N_META_ITER)
        for i in range(N_META_POP):
            r1 = np.random.rand(d)
            A  = 2 * a * r1 - a
            C  = 2 * np.random.rand(d)
            p  = np.random.rand()
            if p < 0.5:
                if np.linalg.norm(A) < 1:
                    D         = np.abs(C * best - whales[i])
                    whales[i] = np.clip(best - A * D, 0, 1)
                else:
                    ri        = np.random.randint(N_META_POP)
                    D         = np.abs(C * whales[ri] - whales[i])
                    whales[i] = np.clip(whales[ri] - A * D, 0, 1)
            else:
                b         = 1
                l         = np.random.uniform(-1, 1, d)
                D         = np.abs(best - whales[i])
                whales[i] = np.clip(
                    D * np.exp(b * l) * np.cos(2 * np.pi * l) + best, 0, 1)
            f = fitness_knn(binarize(whales[i]), X, y)
            if f < bfit:
                best = whales[i].copy()
                bfit = f
        if (t + 1) % 10 == 0:
            print(f"      WOA {t+1}/{N_META_ITER} "
                  f"fit={bfit:.4f} feat={np.sum(binarize(best))}")
    return binarize(best)


def run_hho_once(X, y, seed):
    np.random.seed(seed)
    d      = X.shape[1]
    hawks  = np.random.rand(N_META_POP, d)
    fits   = np.array([fitness_knn(binarize(h), X, y) for h in hawks])
    rabbit = hawks[np.argmin(fits)].copy()
    rfit   = fits.min()
    for t in range(N_META_ITER):
        E1 = 2 * (1 - t / N_META_ITER)
        for i in range(N_META_POP):
            E0 = 2 * np.random.rand() - 1
            E  = E1 * E0
            r  = np.random.rand()
            q  = np.random.rand()
            if np.abs(E) >= 1:
                ri        = np.random.randint(N_META_POP)
                hawks[i]  = np.clip(
                    hawks[ri] - np.random.rand(d) * np.abs(
                        hawks[ri] - 2 * r * hawks[i]), 0, 1)
            else:
                J = 2 * (1 - np.random.rand()) * np.random.rand(d)
                if q >= 0.5:
                    hawks[i] = np.clip(
                        rabbit - E * np.abs(rabbit - hawks[i]), 0, 1)
                else:
                    hawks[i] = np.clip(
                        rabbit - E * np.abs(J * rabbit - hawks[i]), 0, 1)
            f = fitness_knn(binarize(hawks[i]), X, y)
            if f < rfit:
                rabbit = hawks[i].copy()
                rfit   = f
        if (t + 1) % 10 == 0:
            print(f"      HHO {t+1}/{N_META_ITER} "
                  f"fit={rfit:.4f} feat={np.sum(binarize(rabbit))}")
    return binarize(rabbit)


def run_meta_method(name, algo_fn, X, y):
    print(f"\n  {name} — {N_RUNS} independent runs "
          f"({N_META_POP} agents, {N_META_ITER} iters)...")
    all_metrics = []
    for run_id in range(N_RUNS):
        t    = time.time()
        mask = algo_fn(X, y, seed=SEED_BASE + run_id)
        m    = evaluate_single_mask(mask, X, y, run_id)
        if m:
            all_metrics.append(m)
        print(f"    Run {run_id+1}/{N_RUNS}: "
              f"Acc={fmt(m['accuracy'] if m else None)} "
              f"AUC={fmt(m['auc'] if m else None)} "
              f"feat={np.sum(mask)} "
              f"time={time.time()-t:.0f}s")
    result = aggregate_runs(all_metrics)
    print(f"  → Mean: Acc={fmt(result['accuracy_mean'])} "
          f"AUC={fmt(result['auc_mean'])} "
          f"F1={fmt(result['f1_mean'])} "
          f"MCC={fmt(result['mcc_mean'])} "
          f"feat={result['n_features_mean']}")
    return result


def run_filter_method(name, mask, X, y):
    print(f"\n  {name} — fixed mask, {N_RUNS} RF evaluations...")
    all_metrics = [evaluate_single_mask(mask, X, y, i)
                   for i in range(N_RUNS)]
    result = aggregate_runs([m for m in all_metrics if m])
    print(f"  → Acc={fmt(result['accuracy_mean'])} "
          f"AUC={fmt(result['auc_mean'])} "
          f"F1={fmt(result['f1_mean'])} "
          f"MCC={fmt(result['mcc_mean'])} "
          f"feat={result['n_features_mean']}")
    return result


def run_comparison(dataset_name, csv_path):
    print(f"\n{'='*60}")
    print(f"  FEATURE SELECTION COMPARISON — {dataset_name}")
    print(f"  Metaheuristics: {N_RUNS} independent runs each")
    print(f"{'='*60}")

    X, y = load_and_preprocess(csv_path)
    d    = X.shape[1]
    su   = mutual_info_classif(X, y, random_state=42)
    results = {}
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    def save():
        out = os.path.join(OUTPUT_DIR,
              f"{dataset_name.lower()}_fs_comparison.json")
        with open(out, 'w') as f:
            json.dump({'dataset': dataset_name,
                       'methods': results}, f, indent=2)
        print(f"  [Checkpoint saved]")

    # 1. No selection
    r = run_filter_method('No Selection',
                          np.ones(d, dtype=int), X, y)
    r['n_features_mean'] = d
    results['No_Selection'] = r
    save()

    # 2. MI Filter top 10%
    mi_mask = np.zeros(d, dtype=int)
    mi_mask[np.argsort(su)[::-1][:max(10, int(0.10*d))]] = 1
    results['MI_Filter'] = run_filter_method(
        'MI Filter 10%', mi_mask, X, y)
    save()

    # 3. Chi2 Filter top 10%
    try:
        X_pos = X - X.min(axis=0) + 1e-8
        sel   = SelectKBest(chi2, k=max(10, int(0.10*d)))
        sel.fit(X_pos, y)
        chi2_mask = sel.get_support().astype(int)
        results['Chi2_Filter'] = run_filter_method(
            'Chi2 Filter 10%', chi2_mask, X, y)
        save()
    except Exception as e:
        print(f"  Chi2 ERROR: {e}")

    # 4. GWO — 5 independent runs
    results['Standalone_GWO'] = run_meta_method(
        'Standalone GWO', run_gwo_once, X, y)
    save()

    # 5. PSO — 5 independent runs
    results['Standalone_PSO'] = run_meta_method(
        'Standalone PSO', run_pso_once, X, y)
    save()

    # 6. WOA — 5 independent runs
    results['Standalone_WOA'] = run_meta_method(
        'Standalone WOA', run_woa_once, X, y)
    save()

    # 7. HHO — 5 independent runs
    results['Standalone_HHO'] = run_meta_method(
        'Standalone HHO', run_hho_once, X, y)
    save()

    # Final table
    print(f"\n{'='*60}")
    print(f"  FINAL TABLE — {dataset_name}")
    print(f"{'='*60}")
    print(f"  {'Method':<22} {'Acc':>8} {'AUC':>8} "
          f"{'F1':>8} {'MCC':>8} {'Feats':>7}")
    print(f"  {'-'*58}")
    for name, r in results.items():
        if not r:
            continue
        print(f"  {name:<22} "
              f"{fmt(r.get('accuracy_mean')):>8} "
              f"{fmt(r.get('auc_mean')):>8} "
              f"{fmt(r.get('f1_mean')):>8} "
              f"{fmt(r.get('mcc_mean')):>8} "
              f"{str(r.get('n_features_mean','?')):>7}")

    # Add THDOA-CAMGWO
    try:
        smote = json.load(open(
            f'results_smote/{dataset_name.lower()}_checkpoint.json'))
        runs  = smote['runs']
        def agg(k):
            v = [r[k] for r in runs if r.get(k) is not None]
            return round(np.mean(v), 4) if v else None
        nf = round(np.mean([r['n_features_selected'] for r in runs]), 1)
        print(f"  {'THDOA-CAMGWO(Ours)':<22} "
              f"{fmt(agg('rf_accuracy')):>8} "
              f"{fmt(agg('rf_auc')):>8} "
              f"{'---':>8} {'---':>8} "
              f"{nf:>7}")
    except Exception:
        pass

    return results


def main():
    print("\n" + "="*60)
    print("  FAIR FEATURE SELECTION COMPARISON — RFE REMOVED")
    print(f"  Methods: No Selection, MI Filter, Chi2,")
    print(f"           GWO, PSO, WOA, HHO")
    print(f"  Metaheuristics: {N_RUNS} runs × {N_META_POP} agents × {N_META_ITER} iters")
    print(f"  Estimated time: 3-4 hours")
    print("="*60)

    if Path('b3db_preprocessed.csv').exists():
        run_comparison('B3DB', 'b3db_preprocessed.csv')

    if Path('ames_preprocessed.csv').exists():
        run_comparison('Ames', 'ames_preprocessed.csv')

    print(f"\nDone. Results saved to {OUTPUT_DIR}/")


if __name__ == '__main__':
    main()