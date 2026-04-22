import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from thdoa_amgwo import run
import time
import json


def kuncheva_stability_index(masks):
    n = len(masks)
    d = len(masks[0])
    total = 0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            intersection = np.sum(masks[i] & masks[j])
            ki = np.sum(masks[i])
            kj = np.sum(masks[j])
            expected = (ki * kj) / d
            max_val = min(ki, kj) - expected
            if max_val > 0:
                total += (intersection - expected) / max_val
                count += 1
    return total / count if count > 0 else 0.0


def benchmark_classifiers(X, y, mask):
    X_sel = X[:, mask == 1]
    results = {}
    classifiers = {
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'RF':  RandomForestClassifier(n_estimators=100,
                                      random_state=42, n_jobs=-1)
    }
    for name, clf in classifiers.items():
        scores = cross_val_score(clf, X_sel, y, cv=5,
                                 scoring='accuracy')
        proba  = cross_val_score(clf, X_sel, y, cv=5,
                                 scoring='roc_auc')
        results[name] = {
            'accuracy': float(np.mean(scores)),
            'auc':      float(np.mean(proba))
        }
    return results


def run_dataset(csv_path, dataset_name, n_runs=20, seed=42):
    print(f"\n{'='*55}")
    print(f"  Dataset: {dataset_name}")
    print(f"  Runs: {n_runs}  |  File: {csv_path}")
    print(f"{'='*55}")
    df = pd.read_csv(csv_path)
    y  = df['label'].values
    X  = df.drop(columns=['label', 'smiles']).values
    feature_names = df.drop(
        columns=['label', 'smiles']).columns.tolist()
    print(f"  Shape: {X.shape[0]} compounds x {X.shape[1]} features")
    print(f"  Class balance: {y.sum()} positive / "
          f"{(y == 0).sum()} negative")
    print(f"  Dimensionality: {X.shape[1]}/{X.shape[0]} = "
          f"{X.shape[1]/X.shape[0]:.2f}x "
          f"{'HIGH DIMENSIONAL' if X.shape[1]>X.shape[0] else 'standard'}\n")

    all_masks       = []
    all_accs        = []
    all_feat_counts = []
    all_runtimes    = []

    for run_id in range(n_runs):
        np.random.seed(seed + run_id)
        print(f"  Run {run_id+1}/{n_runs} ...", end=' ', flush=True)
        mask, acc, feat_count, elapsed, _ = run(X, y)
        print(f"acc={acc:.4f}  features={feat_count}  "
              f"time={elapsed:.1f}s")
        all_masks.append(mask)
        all_accs.append(acc)
        all_feat_counts.append(feat_count)
        all_runtimes.append(elapsed)

    ksi = kuncheva_stability_index(all_masks)
    best_run  = int(np.argmax(all_accs))
    best_mask = all_masks[best_run]
    classifier_results = benchmark_classifiers(X, y, best_mask)
    freq = np.sum(all_masks, axis=0)
    top20_idx = np.argsort(-freq)[:20]
    top20 = [(feature_names[i], int(freq[i])) for i in top20_idx]

    print(f"\n  {'─'*45}")
    print(f"  RESULTS SUMMARY — {dataset_name}")
    print(f"  {'─'*45}")
    print(f"  Runs completed     : {n_runs}")
    print(f"  Mean accuracy      : {np.mean(all_accs):.4f} "
          f"± {np.std(all_accs):.4f}")
    print(f"  Mean features      : {np.mean(all_feat_counts):.1f} "
          f"± {np.std(all_feat_counts):.1f}")
    print(f"  Feature reduction  : "
          f"{(1-np.mean(all_feat_counts)/X.shape[1])*100:.1f}%")
    print(f"  Mean runtime       : {np.mean(all_runtimes):.1f}s")
    print(f"  Kuncheva SI        : {ksi:.4f}")
    print(f"\n  Classifier benchmarks (best run):")
    for clf_name, res in classifier_results.items():
        print(f"    {clf_name}: Accuracy={res['accuracy']:.4f}  "
              f"AUC={res['auc']:.4f}")
    print(f"\n  Top 5 most selected descriptors:")
    for name, count in top20[:5]:
        print(f"    {name}: selected {count}/{n_runs} runs")

    results = {
        'dataset': dataset_name,
        'n_runs': n_runs,
        'n_compounds': int(X.shape[0]),
        'n_features_total': int(X.shape[1]),
        'high_dimensional': bool(X.shape[1] > X.shape[0]),
        'dim_ratio': float(X.shape[1] / X.shape[0]),
        'mean_accuracy': float(np.mean(all_accs)),
        'std_accuracy':  float(np.std(all_accs)),
        'mean_features': float(np.mean(all_feat_counts)),
        'std_features':  float(np.std(all_feat_counts)),
        'feature_reduction_pct':
            float((1 - np.mean(all_feat_counts)/X.shape[1]) * 100),
        'mean_runtime': float(np.mean(all_runtimes)),
        'kuncheva_stability_index': float(ksi),
        'classifier_benchmarks': classifier_results,
        'top20_descriptors': top20,
        'per_run': [
            {'run': i+1,
             'accuracy': float(all_accs[i]),
             'feature_count': int(all_feat_counts[i]),
             'runtime': float(all_runtimes[i])}
            for i in range(n_runs)
        ]
    }
    out_name = dataset_name.lower().replace(' ', '_') + '_results.json'
    with open(out_name, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {out_name}")
    return results


if __name__ == '__main__':
    N_RUNS = 20
    print("THDOA-AMGWO Feature Selection — Experiment Runner")
    print(f"Runs per dataset: {N_RUNS}")
    datasets = [
        ('dhfr_preprocessed.csv', 'DHFR'),
        ('b3db_preprocessed.csv', 'B3DB'),
        ('ames_preprocessed.csv',  'Ames'),
    ]
    total_start = time.time()
    for csv_path, name in datasets:
        run_dataset(csv_path, name, n_runs=N_RUNS)
    print(f"\n{'='*55}")
    print(f"  ALL EXPERIMENTS COMPLETE")
    print(f"  Total time: {(time.time()-total_start)/60:.1f} minutes")
    print(f"{'='*55}")