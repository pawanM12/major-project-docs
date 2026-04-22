import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import mutual_info_classif
import time
import json


def fitness(solution, X, y, beta=0.9):
    if np.sum(solution) == 0:
        return 1.0
    X_sel = X[:, solution == 1]
    clf = KNeighborsClassifier(n_neighbors=5)
    err = 1 - np.mean(cross_val_score(clf, X_sel, y, cv=5))
    return beta * err + (1 - beta) * np.sum(solution) / len(solution)


def binarize(position):
    return (position > 0.5).astype(int)


def standalone_gwo(X, y, n_agents=30, max_iter=100):
    dim = X.shape[1]
    wolves = np.random.rand(n_agents, dim)
    fitnesses = np.array([fitness(binarize(w), X, y) for w in wolves])
    global_best_fit = float(np.min(fitnesses))
    global_best_wolf = wolves[np.argmin(fitnesses)].copy()
    for t in range(max_iter):
        a = 2 - 2 * (t / max_iter)
        idx = np.argsort(fitnesses)
        aw = wolves[idx[0]]
        bw = wolves[idx[1]]
        dw = wolves[idx[2]]
        new_wolves = wolves.copy()
        for i in range(n_agents):
            Xi = wolves[i]
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X1 = aw - (2*a*r1 - a) * np.abs(2*r2 * aw - Xi)
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X2 = bw - (2*a*r1 - a) * np.abs(2*r2 * bw - Xi)
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X3 = dw - (2*a*r1 - a) * np.abs(2*r2 * dw - Xi)
            new_wolves[i] = np.clip((X1 + X2 + X3) / 3, 0, 1)
        wolves = new_wolves
        fitnesses = np.array([fitness(binarize(w), X, y) for w in wolves])
        curr_best = np.argmin(fitnesses)
        if fitnesses[curr_best] < global_best_fit:
            global_best_fit = float(fitnesses[curr_best])
            global_best_wolf = wolves[curr_best].copy()
    mask = binarize(global_best_wolf)
    clf = KNeighborsClassifier(n_neighbors=5)
    acc = np.mean(cross_val_score(
        clf, X[:, mask == 1], y, cv=5)) if np.sum(mask) > 0 else 0.0
    return mask, acc


def standalone_pso(X, y, n_particles=30, max_iter=100):
    dim = X.shape[1]
    positions  = np.random.rand(n_particles, dim)
    velocities = np.random.rand(n_particles, dim) * 0.1
    pbest      = positions.copy()
    pbest_fit  = np.array([fitness(binarize(p), X, y) for p in positions])
    gbest      = pbest[np.argmin(pbest_fit)].copy()
    gbest_fit  = pbest_fit.min()
    w, c1, c2  = 0.7, 1.5, 1.5
    for t in range(max_iter):
        r1 = np.random.rand(n_particles, dim)
        r2 = np.random.rand(n_particles, dim)
        velocities = (w * velocities
                      + c1 * r1 * (pbest - positions)
                      + c2 * r2 * (gbest - positions))
        positions  = np.clip(positions + velocities, 0, 1)
        fits = np.array([fitness(binarize(p), X, y) for p in positions])
        improved = fits < pbest_fit
        pbest[improved]     = positions[improved]
        pbest_fit[improved] = fits[improved]
        curr_best = np.argmin(pbest_fit)
        if pbest_fit[curr_best] < gbest_fit:
            gbest     = pbest[curr_best].copy()
            gbest_fit = pbest_fit[curr_best]
    mask = binarize(gbest)
    clf  = KNeighborsClassifier(n_neighbors=5)
    acc  = np.mean(cross_val_score(
        clf, X[:, mask == 1], y, cv=5)) if np.sum(mask) > 0 else 0.0
    return mask, acc


def mutual_info_filter(X, y, k_ratio=0.2):
    k = max(1, int(k_ratio * X.shape[1]))
    mi = mutual_info_classif(X, y, random_state=42)
    mi_mask = np.zeros(X.shape[1], dtype=int)
    mi_mask[np.argsort(-mi)[:k]] = 1
    clf = KNeighborsClassifier(n_neighbors=5)
    acc = np.mean(cross_val_score(clf, X[:, mi_mask == 1], y, cv=5))
    return mi_mask, acc


def no_selection(X, y):
    mask = np.ones(X.shape[1], dtype=int)
    clf  = KNeighborsClassifier(n_neighbors=5)
    acc  = np.mean(cross_val_score(clf, X, y, cv=5))
    return mask, acc


def run_baselines_dataset(csv_path, dataset_name, n_runs=10, seed=42):
    print(f"\n{'='*55}")
    print(f"  Baselines: {dataset_name}")
    print(f"  Runs per method: {n_runs}")
    print(f"{'='*55}")
    df = pd.read_csv(csv_path)
    y  = df['label'].values
    X  = df.drop(columns=['label', 'smiles']).values
    print(f"  Shape: {X.shape}")
    print(f"  Dimensionality: {X.shape[1]}/{X.shape[0]} = "
          f"{X.shape[1]/X.shape[0]:.2f}x "
          f"{'HIGH DIMENSIONAL' if X.shape[1]>X.shape[0] else 'standard'}")
    results = {}

    print(f"\n  No Selection...", end=' ', flush=True)
    t0 = time.time()
    mask, acc = no_selection(X, y)
    print(f"acc={acc:.4f}  features={int(np.sum(mask))}  "
          f"time={time.time()-t0:.1f}s")
    results['No_Selection'] = {
        'mean_accuracy': float(acc), 'std_accuracy': 0.0,
        'mean_features': int(X.shape[1]),
        'feature_reduction_pct': 0.0,
        'accuracies': [float(acc)]
    }

    print(f"  Mutual Info Filter ({n_runs} runs)...")
    mi_accs, mi_feats = [], []
    for i in range(n_runs):
        np.random.seed(seed + i)
        mask, acc = mutual_info_filter(X, y)
        mi_accs.append(float(acc))
        mi_feats.append(int(np.sum(mask)))
    print(f"  Result: acc={np.mean(mi_accs):.4f}±{np.std(mi_accs):.4f}  "
          f"features={np.mean(mi_feats):.0f}")
    results['Mutual_Info_Filter'] = {
        'mean_accuracy': float(np.mean(mi_accs)),
        'std_accuracy':  float(np.std(mi_accs)),
        'mean_features': float(np.mean(mi_feats)),
        'feature_reduction_pct':
            float((1 - np.mean(mi_feats)/X.shape[1])*100),
        'accuracies': mi_accs
    }

    print(f"  Standalone GWO ({n_runs} runs)...")
    gwo_accs, gwo_feats = [], []
    for i in range(n_runs):
        np.random.seed(seed + i)
        t0 = time.time()
        print(f"    Run {i+1}/{n_runs}...", end=' ', flush=True)
        mask, acc = standalone_gwo(X, y)
        gwo_accs.append(float(acc))
        gwo_feats.append(int(np.sum(mask)))
        print(f"acc={acc:.4f}  features={int(np.sum(mask))}  "
              f"time={time.time()-t0:.1f}s")
    results['Standalone_GWO'] = {
        'mean_accuracy': float(np.mean(gwo_accs)),
        'std_accuracy':  float(np.std(gwo_accs)),
        'mean_features': float(np.mean(gwo_feats)),
        'feature_reduction_pct':
            float((1 - np.mean(gwo_feats)/X.shape[1])*100),
        'accuracies': gwo_accs
    }

    print(f"  Standalone PSO ({n_runs} runs)...")
    pso_accs, pso_feats = [], []
    for i in range(n_runs):
        np.random.seed(seed + i)
        t0 = time.time()
        print(f"    Run {i+1}/{n_runs}...", end=' ', flush=True)
        mask, acc = standalone_pso(X, y)
        pso_accs.append(float(acc))
        pso_feats.append(int(np.sum(mask)))
        print(f"acc={acc:.4f}  features={int(np.sum(mask))}  "
              f"time={time.time()-t0:.1f}s")
    results['Standalone_PSO'] = {
        'mean_accuracy': float(np.mean(pso_accs)),
        'std_accuracy':  float(np.std(pso_accs)),
        'mean_features': float(np.mean(pso_feats)),
        'feature_reduction_pct':
            float((1 - np.mean(pso_feats)/X.shape[1])*100),
        'accuracies': pso_accs
    }

    print(f"\n  {'─'*45}")
    print(f"  BASELINE SUMMARY — {dataset_name}")
    print(f"  {'─'*45}")
    for method, res in results.items():
        print(f"  {method:25s}: acc={res['mean_accuracy']:.4f}  "
              f"features={res['mean_features']:.0f}  "
              f"reduction={res['feature_reduction_pct']:.1f}%")

    out = {
        'dataset': dataset_name,
        'n_compounds': int(X.shape[0]),
        'n_features_total': int(X.shape[1]),
        'high_dimensional': bool(X.shape[1] > X.shape[0]),
        'dim_ratio': float(X.shape[1]/X.shape[0]),
        'n_runs': n_runs,
        'baselines': results
    }
    fname = dataset_name.lower().replace(' ', '_') + '_baselines.json'
    with open(fname, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved to {fname}")
    return out


if __name__ == '__main__':
    N_RUNS = 10
    print("Baseline Comparison Runner")
    print(f"Runs per method per dataset: {N_RUNS}\n")
    datasets = [
        ('dhfr_preprocessed.csv', 'DHFR'),
        ('b3db_preprocessed.csv', 'B3DB'),
        ('ames_preprocessed.csv',  'Ames'),
    ]
    for csv_path, name in datasets:
        run_baselines_dataset(csv_path, name, n_runs=N_RUNS)
    print("\nAll baselines complete.")