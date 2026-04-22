import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import mutual_info_classif
import time


def fitness(solution, X, y, beta=0.9):
    if np.sum(solution) == 0:
        return 1.0
    X_sel = X[:, solution == 1]
    clf = KNeighborsClassifier(n_neighbors=5)
    err = 1 - np.mean(cross_val_score(clf, X_sel, y, cv=5))
    return beta * err + (1 - beta) * np.sum(solution) / len(solution)


def binarize(position):
    return (position > 0.5).astype(int)


def heat_diffusion(agents, diffusion_rate=0.1):
    new_agents = agents.copy()
    for i in range(len(agents)):
        pool = [j for j in range(len(agents)) if j != i]
        neighbors = np.random.choice(pool, size=3, replace=False)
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
    top_k = int(alpha * len(SU))
    top_indices = np.argsort(-scores)[:top_k]
    selected = np.where(best_bin_agent == 1)[0]
    return np.array(sorted(np.union1d(top_indices, selected)))


def THDOA(X, y, n_agents=20, max_iter=50, track_convergence=False):
    dim = X.shape[1]
    agents, SU = piecewise_init(X, y, n_agents)
    reduced_indices = np.arange(dim)
    bin_agents = np.array([binarize(a) for a in agents])
    fitness_vals = np.array([fitness(b, X, y) for b in bin_agents])
    best_idx = np.argmin(fitness_vals)
    best_agent = agents[best_idx].copy()
    best_fitness = fitness_vals[best_idx]
    convergence = [float(best_fitness)] if track_convergence else None

    for t in range(max_iter):
        agents = heat_diffusion(agents)
        agents = cooling(agents)
        bin_agents = np.array([binarize(a) for a in agents])
        fitness_vals = np.array([fitness(b, X, y) for b in bin_agents])
        curr_best_idx = np.argmin(fitness_vals)
        if fitness_vals[curr_best_idx] < best_fitness:
            best_fitness = fitness_vals[curr_best_idx]
            best_agent = agents[curr_best_idx].copy()
        if track_convergence:
            convergence.append(float(best_fitness))
        if (t + 1) % (max_iter // 5) == 0:
            freq = np.sum(bin_agents, axis=0)
            D = X.shape[1]
            if D <= 1000:
                alpha = 0.5 + 0.5 * np.random.rand()
            elif D <= 5000:
                alpha = 0.1 + 0.4 * np.random.rand()
            else:
                alpha = 0.05 + 0.05 * np.random.rand()
            selected = binarize(best_agent)
            reduced = reduce_feature_space(SU, freq, selected, alpha)
            X = X[:, reduced]
            SU = SU[reduced]
            agents = agents[:, reduced]
            best_agent = best_agent[reduced]
            reduced_indices = reduced_indices[reduced]

    return binarize(best_agent), reduced_indices, SU, convergence


def GWO(X, y, initial_best, n_agents=30, max_iter=50,
        track_convergence=False):
    dim = X.shape[1]
    wolves = np.random.rand(n_agents, dim)
    wolves[0] = initial_best.copy()
    fitnesses = np.array([fitness(binarize(w), X, y) for w in wolves])
    global_best_fit = float(np.min(fitnesses))
    global_best_wolf = wolves[np.argmin(fitnesses)].copy()
    convergence = [global_best_fit] if track_convergence else None

    for t in range(max_iter):
        a = 2 * (1 - (t ** 2) / (max_iter ** 2))
        idx = np.argsort(fitnesses)
        aw = wolves[idx[0]]
        bw = wolves[idx[1]]
        dw = wolves[idx[2]]
        new_wolves = wolves.copy()
        for i in range(n_agents):
            Xi = wolves[i]
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X1 = aw - (2 * a * r1 - a) * np.abs(2 * r2 * aw - Xi)
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X2 = bw - (2 * a * r1 - a) * np.abs(2 * r2 * bw - Xi)
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X3 = dw - (2 * a * r1 - a) * np.abs(2 * r2 * dw - Xi)
            Xnew = (X1 + X2 + X3) / 3
            sparsity = np.sum(binarize(Xnew)) / dim
            mut_prob = 0.1 + 0.4 * sparsity
            if np.random.rand() < mut_prob:
                mutation = np.random.rand(dim)
                Xnew = np.where(mutation < 0.5, Xnew * 0.8, Xnew)
            new_wolves[i] = np.clip(Xnew, 0, 1)
        wolves = new_wolves
        fitnesses = np.array([fitness(binarize(w), X, y) for w in wolves])
        curr_best_idx = np.argmin(fitnesses)
        if fitnesses[curr_best_idx] < global_best_fit:
            global_best_fit = float(fitnesses[curr_best_idx])
            global_best_wolf = wolves[curr_best_idx].copy()
        if track_convergence:
            convergence.append(global_best_fit)

    return binarize(global_best_wolf), convergence


def final_pruning(X, y, selected_indices, best_bin, SU,
                  base_acc=None, tol=0.001):
    X_selected = X[:, selected_indices]
    curr_features = np.where(best_bin == 1)[0]
    if len(curr_features) == 0:
        return np.zeros(X.shape[1], dtype=int)
    if base_acc is None:
        clf = KNeighborsClassifier(n_neighbors=5)
        base_acc = np.mean(cross_val_score(
            clf, X_selected[:, curr_features], y, cv=5))
    SU_sel = SU[curr_features]
    ranks = np.argsort(SU_sel)
    features_to_try = curr_features[ranks]
    keep_mask = np.ones(len(curr_features), dtype=bool)
    for feat_idx in features_to_try:
        pos = np.where(curr_features == feat_idx)[0][0]
        temp_mask = keep_mask.copy()
        temp_mask[pos] = 0
        selected_temp = curr_features[temp_mask]
        if len(selected_temp) == 0:
            continue
        clf = KNeighborsClassifier(n_neighbors=5)
        acc_temp = np.mean(cross_val_score(
            clf, X_selected[:, selected_temp], y, cv=5))
        if acc_temp >= base_acc - tol:
            keep_mask[pos] = 0
            base_acc = acc_temp
    curr_features = curr_features[keep_mask]
    improved = True
    while improved:
        improved = False
        for feat_idx in curr_features.copy():
            temp_features = np.setdiff1d(curr_features, [feat_idx])
            if len(temp_features) == 0:
                continue
            clf = KNeighborsClassifier(n_neighbors=5)
            acc_temp = np.mean(cross_val_score(
                clf, X_selected[:, temp_features], y, cv=5))
            if acc_temp >= base_acc - tol:
                curr_features = temp_features
                base_acc = acc_temp
                improved = True
                break
    final_mask = np.zeros(X.shape[1], dtype=int)
    final_mask[selected_indices[curr_features]] = 1
    return final_mask


def run(X, y, track_convergence=False):
    start = time.time()
    thdoa_best, selected_indices, SU, thdoa_conv = THDOA(
        X, y, track_convergence=track_convergence)
    X_reduced = X[:, selected_indices]
    gwo_best, gwo_conv = GWO(
        X_reduced, y, initial_best=thdoa_best,
        track_convergence=track_convergence)
    pruned_best = final_pruning(X, y, selected_indices, gwo_best, SU)
    clf = KNeighborsClassifier(n_neighbors=5)
    acc = np.mean(cross_val_score(
        clf, X[:, pruned_best == 1], y, cv=5)) \
        if np.sum(pruned_best) > 0 else 0.0
    feature_count = int(np.sum(pruned_best))
    elapsed = time.time() - start
    convergence = {'thdoa': thdoa_conv, 'gwo': gwo_conv} \
        if track_convergence else None
    return pruned_best, acc, feature_count, elapsed, convergence