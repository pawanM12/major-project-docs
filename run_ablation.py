import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from scipy.stats import wilcoxon
from thdoa_amgwo import THDOA, GWO, final_pruning, run
import time
import json


def run_thdoa_only(X, y):
    start = time.time()
    thdoa_best, sel_idx, SU, _ = THDOA(X, y)
    mask = np.zeros(X.shape[1], dtype=int)
    if len(sel_idx) > 0 and np.sum(thdoa_best) > 0:
        mask[sel_idx[thdoa_best == 1]] = 1
    clf = KNeighborsClassifier(n_neighbors=5)
    acc = np.mean(cross_val_score(
        clf, X[:, mask == 1], y, cv=5)) if np.sum(mask) > 0 else 0.0
    return mask, float(acc), int(np.sum(mask)), time.time() - start


def run_gwo_only(X, y):
    start = time.time()
    dim = X.shape[1]
    initial = np.random.rand(dim)
    gwo_best, _ = GWO(X, y, initial_best=initial)
    clf = KNeighborsClassifier(n_neighbors=5)
    acc = np.mean(cross_val_score(
        clf, X[:, gwo_best == 1], y, cv=5)) if np.sum(gwo_best) > 0 else 0.0
    return gwo_best, float(acc), int(np.sum(gwo_best)), time.time() - start


def run_no_pruning(X, y):
    start = time.time()
    thdoa_best, sel_idx, SU, _ = THDOA(X, y)
    X_reduced = X[:, sel_idx]
    gwo_best, _ = GWO(X_reduced, y, initial_best=thdoa_best)
    mask = np.zeros(X.shape[1], dtype=int)
    if np.sum(gwo_best) > 0:
        mask[sel_idx[gwo_best == 1]] = 1
    clf = KNeighborsClassifier(n_neighbors=5)
    acc = np.mean(cross_val_score(
        clf, X[:, mask == 1], y, cv=5)) if np.sum(mask) > 0 else 0.0
    return mask, float(acc), int(np.sum(mask)), time.time() - start


def run_full(X, y):
    mask, acc, feat_count, elapsed, _ = run(X, y)
    return mask, float(acc), feat_count, elapsed


def run_ablation_dataset(csv_path, dataset_name, n_runs=10, seed=42):
    print(f"\n{'='*55}")
    print(f"  Ablation: {dataset_name}")
    print(f"  Runs per variant: {n_runs}")
    print(f"{'='*55}")
    df = pd.read_csv(csv_path)
    y  = df['label'].values
    X  = df.drop(columns=['label', 'smiles']).values
    print(f"  Shape: {X.shape}\n")

    variants = {
        'THDOA_only':  run_thdoa_only,
        'GWO_only':    run_gwo_only,
        'THDOA_GWO':   run_no_pruning,
        'THDOA_AMGWO': run_full,
    }
    results = {}

    for v_name, v_func in variants.items():
        print(f"  Variant: {v_name}")
        accs, feats, runtimes = [], [], []
        for i in range(n_runs):
            np.random.seed(seed + i)
            print(f"    Run {i+1}/{n_runs}...", end=' ', flush=True)
            _, acc, feat_count, elapsed = v_func(X, y)
            accs.append(acc)
            feats.append(feat_count)
            runtimes.append(elapsed)
            print(f"acc={acc:.4f}  features={feat_count}  "
                  f"time={elapsed:.1f}s")
        print(f"  Summary: acc={np.mean(accs):.4f}±{np.std(accs):.4f}  "
              f"features={np.mean(feats):.1f}\n")
        results[v_name] = {
            'accuracies':    [float(a) for a in accs],
            'mean_accuracy': float(np.mean(accs)),
            'std_accuracy':  float(np.std(accs)),
            'mean_features': float(np.mean(feats)),
            'std_features':  float(np.std(feats)),
            'mean_runtime':  float(np.mean(runtimes)),
        }

    print(f"  Statistical tests (Wilcoxon signed-rank):")
    full_accs = results['THDOA_AMGWO']['accuracies']
    stat_results = {}
    for v_name in ['THDOA_only', 'GWO_only', 'THDOA_GWO']:
        other_accs = results[v_name]['accuracies']
        try:
            stat, p_val = wilcoxon(full_accs, other_accs)
            sig = 'SIGNIFICANT (p<0.05)' if p_val < 0.05 else 'not significant'
            print(f"    vs {v_name:15s}: p={p_val:.4f}  {sig}")
            stat_results[v_name] = {
                'statistic': float(stat),
                'p_value':   float(p_val),
                'significant': bool(p_val < 0.05)
            }
        except Exception as e:
            print(f"    vs {v_name}: skipped ({e})")
            stat_results[v_name] = {
                'statistic': None, 'p_value': None, 'significant': None}

    out = {
        'dataset': dataset_name, 'n_runs': n_runs,
        'variants': results, 'wilcoxon_tests': stat_results
    }
    fname = dataset_name.lower().replace(' ', '_') + '_ablation.json'
    with open(fname, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved to {fname}")
    return out


if __name__ == '__main__':
    N_RUNS = 10
    print("Ablation Study Runner")
    print(f"Runs per variant per dataset: {N_RUNS}\n")
    datasets = [
        ('dhfr_preprocessed.csv', 'DHFR'),
        ('b3db_preprocessed.csv', 'B3DB'),
        ('ames_preprocessed.csv',  'Ames'),
    ]
    for csv_path, name in datasets:
        run_ablation_dataset(csv_path, name, n_runs=N_RUNS)
    print("\nAblation study complete.")