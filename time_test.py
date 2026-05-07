"""
time_test.py - Single-seed timing test of THDOA + GWO + pruning
on B3DB and Ames preprocessed CSVs.

No algorithm changes. Adds:
  - reproducible seed
  - per-stage wall-clock timing
  - fitness call counter
  - selected feature count after each stage
"""
import numpy as np
import pandas as pd
import time
import json
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import MinMaxScaler

# ============================================================
#  Fitness call counter (wraps fitness without changing logic)
# ============================================================
FITNESS_CALLS = 0

def fitness(solution, X, y, beta=0.9):
    global FITNESS_CALLS
    FITNESS_CALLS += 1
    if np.sum(solution) == 0:
        return 1.0
    X_sel = X[:, solution == 1]
    clf = KNeighborsClassifier(n_neighbors=5)
    err = 1 - np.mean(cross_val_score(clf, X_sel, y, cv=5))
    feature_ratio = np.sum(solution) / len(solution)
    return beta * err + (1 - beta) * feature_ratio

def binarize(position):
    return (position > 0.5).astype(int)

def heat_diffusion(agents, diffusion_rate=0.1):
    new_agents = agents.copy()
    for i in range(len(agents)):
        neighbors = np.random.choice(len(agents), size=3, replace=False)
        neighbor_avg = np.mean(agents[neighbors], axis=0)
        new_agents[i] += diffusion_rate * (neighbor_avg - agents[i])
    return np.clip(new_agents, 0, 1)

def cooling(agents, cooling_factor=0.99):
    return agents * cooling_factor

def piecewise_init(X, y, n_agents):
    SU = mutual_info_classif(X, y)
    feature_ranks = np.argsort(-SU)
    D = X.shape[1]
    M = max(1, int(0.1 * D))
    agents = np.zeros((n_agents, D))
    for i in range(n_agents):
        L = max(round((D / n_agents) * (i + 1)), M)
        for d in range(D):
            if d < M:
                agents[i, feature_ranks[d]] = 0.4 * np.random.rand() + 0.6
            elif d < L:
                agents[i, feature_ranks[d]] = np.random.rand()
    return np.clip(agents, 0, 1), SU

def comprehensive_score(SU, freq, lam=0.5):
    freq_norm = freq / np.max(freq) if np.max(freq) > 0 else freq
    su_norm = SU / np.max(SU) if np.max(SU) > 0 else SU
    return lam * freq_norm + (1 - lam) * su_norm

def reduce_feature_space(SU, freq, best_bin_agent, alpha):
    scores = comprehensive_score(SU, freq)
    D = len(SU)
    top_k = int(alpha * D)
    top_indices = np.argsort(-scores)[:top_k]
    selected = np.where(best_bin_agent == 1)[0]
    new_space = np.union1d(top_indices, selected)
    return np.array(sorted(new_space))

def THDOA(X, y, n_agents=20, max_iter=50):
    dim = X.shape[1]
    agents, SU = piecewise_init(X, y, n_agents)
    reduced_indices = np.arange(dim)

    bin_agents = np.array([binarize(a) for a in agents])
    fitness_vals = np.array([fitness(b, X, y) for b in bin_agents])
    best_idx = np.argmin(fitness_vals)
    best_agent = agents[best_idx].copy()
    best_bin = binarize(best_agent)
    best_fitness = fitness_vals[best_idx]

    for t in range(max_iter):
        agents = heat_diffusion(agents)
        agents = cooling(agents)
        bin_agents = np.array([binarize(a) for a in agents])
        fitness_vals = np.array([fitness(b, X, y) for b in bin_agents])
        curr_best_idx = np.argmin(fitness_vals)
        if fitness_vals[curr_best_idx] < best_fitness:
            best_fitness = fitness_vals[curr_best_idx]
            best_agent = agents[curr_best_idx].copy()
            best_bin = binarize(best_agent)

        if (t + 1) % (max_iter // 5) == 0:
            freq = np.sum(bin_agents, axis=0)
            D = X.shape[1]
            if D <= 1000:
                alpha = 0.5 + (1 - 0.5) * np.random.rand()
            elif D <= 5000:
                alpha = 0.1 + (0.5 - 0.1) * np.random.rand()
            else:
                alpha = 0.05 + (0.1 - 0.05) * np.random.rand()
            selected = binarize(best_agent)
            reduced = reduce_feature_space(SU, freq, selected, alpha)

            X = X[:, reduced]
            SU = SU[reduced]
            agents = agents[:, reduced]
            best_agent = best_agent[reduced]
            reduced_indices = reduced_indices[reduced]
            best_bin = binarize(best_agent)

            print(f"    [THDOA iter {t+1}/{max_iter}] reduced dim -> {X.shape[1]} | "
                  f"best fitness = {best_fitness:.4f} | "
                  f"fitness calls so far = {FITNESS_CALLS}", flush=True)

    return binarize(best_agent), reduced_indices, SU

def GWO(X, y, initial_best, n_agents=30, max_iter=50):
    dim = X.shape[1]
    wolves = np.random.rand(n_agents, dim)
    wolves[0] = initial_best.copy()
    fitnesses = np.array([fitness(binarize(w), X, y) for w in wolves])

    for t in range(max_iter):
        a = 2 * (1 - (t ** 2) / (max_iter ** 2))
        idx = np.argsort(fitnesses)
        alpha = wolves[idx[0]]
        beta = wolves[idx[1]]
        delta = wolves[idx[2]]
        new_wolves = wolves.copy()

        for i in range(n_agents):
            Xi = wolves[i]
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A1 = 2 * a * r1 - a; C1 = 2 * r2
            X1 = alpha - A1 * np.abs(C1 * alpha - Xi)
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A2 = 2 * a * r1 - a; C2 = 2 * r2
            X2 = beta - A2 * np.abs(C2 * beta - Xi)
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A3 = 2 * a * r1 - a; C3 = 2 * r2
            X3 = delta - A3 * np.abs(C3 * delta - Xi)
            Xnew = (X1 + X2 + X3) / 3
            bin_sol = binarize(Xnew)
            sparsity = np.sum(bin_sol) / dim
            mut_prob = 0.1 + 0.4 * sparsity
            if np.random.rand() < mut_prob:
                mutation = np.random.rand(dim)
                Xnew = np.where(mutation < 0.5, Xnew * 0.8, Xnew)
            new_wolves[i] = np.clip(Xnew, 0, 1)

        wolves = new_wolves
        fitnesses = np.array([fitness(binarize(w), X, y) for w in wolves])

        if (t + 1) % 10 == 0:
            print(f"    [GWO iter {t+1}/{max_iter}] best fitness = {np.min(fitnesses):.4f} | "
                  f"selected = {np.sum(binarize(wolves[np.argmin(fitnesses)]))} | "
                  f"fitness calls so far = {FITNESS_CALLS}", flush=True)

    best_idx = np.argmin(fitnesses)
    return binarize(wolves[best_idx])

def final_pruning(X, y, selected_indices, best_bin, SU, base_acc=None, tol=0.001):
    X_selected = X[:, selected_indices]
    curr_features = np.where(best_bin == 1)[0]
    if base_acc is None:
        clf = KNeighborsClassifier(n_neighbors=5)
        base_acc = np.mean(cross_val_score(clf, X_selected[:, curr_features], y, cv=5))

    SU_sel = SU[curr_features]
    ranks = np.argsort(SU_sel)
    features_to_try = curr_features[ranks]
    keep_mask = np.ones(len(curr_features), dtype=bool)

    for i, feat_idx in enumerate(features_to_try):
        temp_mask = keep_mask.copy()
        temp_mask[np.where(curr_features == feat_idx)[0][0]] = 0
        selected_temp = curr_features[temp_mask]
        clf = KNeighborsClassifier(n_neighbors=5)
        acc_temp = np.mean(cross_val_score(clf, X_selected[:, selected_temp], y, cv=5))
        if acc_temp >= base_acc - tol:
            keep_mask[np.where(curr_features == feat_idx)[0][0]] = 0
            base_acc = acc_temp

    curr_features = curr_features[keep_mask]
    improved = True
    while improved:
        improved = False
        for feat_idx in curr_features.copy():
            temp_features = np.setdiff1d(curr_features, [feat_idx])
            clf = KNeighborsClassifier(n_neighbors=5)
            acc_temp = np.mean(cross_val_score(clf, X_selected[:, temp_features], y, cv=5))
            if acc_temp >= base_acc - tol:
                curr_features = temp_features
                base_acc = acc_temp
                improved = True
                break

    final_mask = np.zeros(X.shape[1], dtype=int)
    final_mask[selected_indices[curr_features]] = 1
    return final_mask

# ============================================================
#  Single run with per-stage timing
# ============================================================
def timed_run(X, y, seed=42):
    global FITNESS_CALLS
    FITNESS_CALLS = 0
    np.random.seed(seed)

    print(f"\n  Starting THDOA (input dim = {X.shape[1]})...", flush=True)
    t0 = time.time()
    thdoa_best, selected_indices, SU = THDOA(X, y)
    t_thdoa = time.time() - t0
    n_after_thdoa = len(selected_indices)
    calls_thdoa = FITNESS_CALLS
    print(f"  THDOA done in {t_thdoa/60:.2f} min | "
          f"reduced dim = {n_after_thdoa} | "
          f"fitness calls = {calls_thdoa}", flush=True)

    print(f"\n  Starting GWO (input dim = {n_after_thdoa})...", flush=True)
    t0 = time.time()
    X_reduced = X[:, selected_indices]
    gwo_best = GWO(X_reduced, y, initial_best=thdoa_best)
    t_gwo = time.time() - t0
    n_after_gwo = int(np.sum(gwo_best))
    calls_gwo = FITNESS_CALLS - calls_thdoa
    print(f"  GWO done in {t_gwo/60:.2f} min | "
          f"selected after GWO = {n_after_gwo} | "
          f"fitness calls = {calls_gwo}", flush=True)

    print(f"\n  Starting final pruning...", flush=True)
    t0 = time.time()
    pruned_best = final_pruning(X, y, selected_indices, gwo_best, SU)
    t_prune = time.time() - t0
    n_final = int(np.sum(pruned_best))
    calls_prune = FITNESS_CALLS - calls_thdoa - calls_gwo
    print(f"  Pruning done in {t_prune/60:.2f} min | "
          f"final selected = {n_final} | "
          f"fitness calls = {calls_prune}", flush=True)

    final_fitness = fitness(pruned_best, X, y)
    acc = 1 - final_fitness

    return {
        'final_mask': pruned_best.tolist(),
        'acc': float(acc),
        'n_features': int(n_final),
        'time_thdoa_s': t_thdoa,
        'time_gwo_s': t_gwo,
        'time_prune_s': t_prune,
        'time_total_s': t_thdoa + t_gwo + t_prune,
        'fitness_calls_thdoa': calls_thdoa,
        'fitness_calls_gwo': calls_gwo,
        'fitness_calls_prune': calls_prune,
        'fitness_calls_total': FITNESS_CALLS,
    }

# ============================================================
#  Data loading (matches your existing preprocessing)
# ============================================================
def load_data(csv_path, label_col='active'):
    df = pd.read_csv(csv_path)
    y = df[label_col].values.astype(int)
    df = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    df = df.dropna(axis=1, thresh=int(len(df) * 0.8))
    df = df.fillna(df.median())
    df = df.loc[:, df.var() > 0]
    return MinMaxScaler().fit_transform(df.values), y

# ============================================================
#  Main
# ============================================================
if __name__ == '__main__':
    overall_t0 = time.time()
    results = {}

    for name, csv in [('B3DB', 'b3db_preprocessed.csv'),
                      ('Ames', 'ames_preprocessed.csv')]:
        print(f"\n{'='*60}\n  {name}\n{'='*60}", flush=True)
        X, y = load_data(csv)
        print(f"  Loaded: X={X.shape}, y={y.shape}, "
              f"positives={int(y.sum())}/{len(y)}", flush=True)

        out = timed_run(X, y, seed=42)
        results[name] = out

        print(f"\n  --- {name} SUMMARY ---")
        print(f"  Total time      : {out['time_total_s']/60:.2f} min")
        print(f"    THDOA         : {out['time_thdoa_s']/60:.2f} min "
              f"({out['fitness_calls_thdoa']} fitness calls)")
        print(f"    GWO           : {out['time_gwo_s']/60:.2f} min "
              f"({out['fitness_calls_gwo']} fitness calls)")
        print(f"    Pruning       : {out['time_prune_s']/60:.2f} min "
              f"({out['fitness_calls_prune']} fitness calls)")
        print(f"  Final features  : {out['n_features']}")
        print(f"  Final accuracy  : {out['acc']:.4f}")
        print(f"  Total fit calls : {out['fitness_calls_total']}")

    overall = time.time() - overall_t0
    print(f"\n{'='*60}\n  GRAND TOTAL: {overall/60:.2f} min "
          f"for 1 seed × 2 datasets\n{'='*60}", flush=True)

    # Save for reference
    with open('time_test_results.json', 'w') as f:
        json.dump(results, f, indent=2,
                  default=lambda o: o.tolist() if hasattr(o, 'tolist') else o)
    print(f"  Results saved to time_test_results.json", flush=True)