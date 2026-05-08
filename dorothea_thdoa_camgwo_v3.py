"""
Dorothea-adapted THDOA-CAMGWO.

Modifications relative to the original (thdoa_camgwo.py):
  - Operates on a dense 5000-dim chi2-filtered matrix (sparse 100K -> dense 5000).
  - Fitness uses LightGBM (class_weight='balanced') + AUC + StratifiedKFold(3).
  - Greedy pruning uses AUC instead of accuracy.
  - Reduced iteration counts (THDOA=20, CAMGWO=20, with multi-swarm 3x7).
  - Mutual information / SU computed on the filtered space and used for sine
    chaotic init weighting and adaptive space reduction (unchanged in spirit).

The metaheuristic logic — sine chaotic init, heat-diffusion update with cooling,
adaptive space reduction every prune_every iterations, multi-swarm CAMGWO with
QOBL and inter-swarm exchange, and greedy pruning — is preserved.

Public API:
    run_thdoa_camgwo(X_filtered_dense, y, seed,
                     max_iter_thdoa=20, max_iter_camgwo=20)
        -> dict with keys:
            'selected_mask_filtered' : (5000,) uint8 mask in filtered space
            'fitness_history'        : {'thdoa': [...], 'camgwo': [...]}
            'timings'                : per-stage seconds
            'n_features_per_stage'   : counts after each stage
            'best_fitness_per_stage' : final fitness per stage
            'pruning_passes'         : per-pass features remaining
"""
from __future__ import annotations

import time
import warnings
from typing import Dict

import numpy as np
import lightgbm as lgb
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Default config (spec values)
# ---------------------------------------------------------------------------
CFG_DEFAULT = {
    # v3: bigger swarm + more iterations, pruning still skipped
    "thdoa_agents":       30,   # v2b: 20
    "thdoa_iters":        40,   # v2b: 20
    "thdoa_r":            0.1,
    "thdoa_cooling":      0.99,
    "thdoa_prune_every":  10,
    "n_swarms":           3,
    "wolves_per_swarm":   10,   # v2b: 7  (3 x 10 = 30 wolves)
    "camgwo_iters":       40,   # v2b: 20
    "exchange_every":     10,
    "obl_every":          5,
    "obl_rate":           0.3,
    "prune_tol":          0.001,
    "prune_passes":       2,
    "alpha":              0.9,
    "cv_folds":           3,
    "lgb_n_estimators":   50,
    "lgb_learning_rate":  0.1,
    "lgb_num_leaves":     31,
    "lgb_n_jobs":         2,
}


# ---------------------------------------------------------------------------
# Fitness
# ---------------------------------------------------------------------------
def _stratified_auc(X_sel: np.ndarray, y: np.ndarray, seed: int, cfg: dict) -> float:
    skf = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X_sel, y):
        clf = lgb.LGBMClassifier(
            n_estimators=cfg["lgb_n_estimators"],
            learning_rate=cfg["lgb_learning_rate"],
            num_leaves=cfg["lgb_num_leaves"],
            class_weight="balanced",
            n_jobs=cfg["lgb_n_jobs"],
            verbose=-1,
            random_state=seed,
        )
        clf.fit(X_sel[tr], y[tr])
        p = clf.predict_proba(X_sel[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs))


def fitness(mask: np.ndarray, X: np.ndarray, y: np.ndarray, seed: int, cfg: dict) -> float:
    if mask.sum() == 0:
        return 1.0
    X_sel = X[:, mask.astype(bool)]
    auc = _stratified_auc(X_sel, y, seed, cfg)
    err = 1.0 - auc
    return cfg["alpha"] * err + (1.0 - cfg["alpha"]) * (mask.sum() / X.shape[1])


def auc_only(mask: np.ndarray, X: np.ndarray, y: np.ndarray, seed: int, cfg: dict) -> float:
    if mask.sum() == 0:
        return 0.0
    X_sel = X[:, mask.astype(bool)]
    return _stratified_auc(X_sel, y, seed, cfg)


# ---------------------------------------------------------------------------
# Continuous -> binary
# ---------------------------------------------------------------------------
def binarize(position: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    transfer = np.abs(np.tanh(position - 0.5))
    return (rng.random(len(position)) < transfer).astype(np.uint8)


# ---------------------------------------------------------------------------
# THDOA Stage 1
# ---------------------------------------------------------------------------
def sine_chaotic_init(n_agents: int, d: int, su_scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    agents = np.zeros((n_agents, d))
    x = rng.random()
    for i in range(n_agents):
        seq = np.zeros(d)
        for j in range(d):
            x = abs(np.sin(np.pi * x))
            seq[j] = x
        su_norm = su_scores / (su_scores.max() + 1e-8)
        agents[i] = seq * (0.3 + 0.7 * su_norm)
    return np.clip(agents, 0.0, 1.0)


def thdoa_space_reduction(agents: np.ndarray, su_scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    bin_agents = np.array([binarize(a, rng) for a in agents])
    freq = np.mean(bin_agents, axis=0)
    su_norm = su_scores / (su_scores.max() + 1e-8)
    freq_norm = freq / (freq.max() + 1e-8)
    combined = 0.5 * freq_norm + 0.5 * su_norm
    threshold = np.percentile(combined, 20)
    agents = agents.copy()
    agents[:, combined < threshold] *= 0.5
    return agents


def thdoa_stage1(X, y, su_scores, seed, cfg, rng, log):
    n_agents = cfg["thdoa_agents"]
    T = cfg["thdoa_iters"]
    r = cfg["thdoa_r"]
    cooling = cfg["thdoa_cooling"]
    prune_ev = cfg["thdoa_prune_every"]
    d = X.shape[1]

    agents = sine_chaotic_init(n_agents, d, su_scores, rng)
    fits = np.array([fitness(binarize(a, rng), X, y, seed, cfg) for a in agents])

    best_idx = np.argmin(fits)
    best_agent = agents[best_idx].copy()
    best_fit = fits[best_idx]
    convergence = []
    cur_r = r

    for t in range(T):
        new_agents = agents.copy()
        for i in range(n_agents):
            others = [j for j in range(n_agents) if j != i]
            nb = rng.choice(others, 3, replace=False)
            nb_mean = np.mean(agents[nb], axis=0)
            new_agents[i] = np.clip(agents[i] + cur_r * (nb_mean - agents[i]), 0, 1)

        cur_r *= cooling

        new_fits = np.array([fitness(binarize(a, rng), X, y, seed, cfg) for a in new_agents])
        improved = new_fits < fits
        agents[improved] = new_agents[improved]
        fits[improved] = new_fits[improved]

        cur_best = np.argmin(fits)
        if fits[cur_best] < best_fit:
            best_agent = agents[cur_best].copy()
            best_fit = fits[cur_best]

        convergence.append(float(best_fit))

        if (t + 1) % prune_ev == 0:
            agents = thdoa_space_reduction(agents, su_scores, rng)

        log(f"    THDOA {t+1:2d}/{T} | fit={best_fit:.4f} | "
            f"feat={int(binarize(best_agent, rng).sum())}")

    return best_agent, best_fit, convergence


# ---------------------------------------------------------------------------
# CAMGWO Stage 2
# ---------------------------------------------------------------------------
def gwo_position_update(wolf, alpha_w, beta_w, delta_w, a, rng):
    new_pos = np.zeros(len(wolf))
    for leader in (alpha_w, beta_w, delta_w):
        r1 = rng.random(len(wolf))
        r2 = rng.random(len(wolf))
        A = 2 * a * r1 - a
        C = 2 * r2
        D = np.abs(C * leader - wolf)
        new_pos += leader - A * D
    return np.clip(new_pos / 3, 0.0, 1.0)


def update_one_swarm(wolves, X, y, a, seed, cfg, rng):
    fits = np.array([fitness(binarize(w, rng), X, y, seed, cfg) for w in wolves])
    sorted_idx = np.argsort(fits)
    a_w = wolves[sorted_idx[0]]
    b_w = wolves[sorted_idx[1]]
    d_w = wolves[sorted_idx[2]]
    new = np.array([gwo_position_update(w, a_w, b_w, d_w, a, rng) for w in wolves])
    return new, a_w.copy(), float(fits[sorted_idx[0]])


def apply_quasi_obl(wolves, X, y, seed, cfg, rng):
    fits = np.array([fitness(binarize(w, rng), X, y, seed, cfg) for w in wolves])
    worst = np.argsort(fits)[::-1]
    n_apply = max(1, int(len(wolves) * cfg["obl_rate"]))
    new = wolves.copy()
    for idx in worst[:n_apply]:
        rr = rng.random(wolves.shape[1])
        cand = np.clip(wolves[idx] + rr * (1.0 - 2 * wolves[idx]), 0, 1)
        cand_fit = fitness(binarize(cand, rng), X, y, seed, cfg)
        if cand_fit < fits[idx]:
            new[idx] = cand
    return new


def camgwo_stage2(X, y, warm_start, su_scores, seed, cfg, rng, log):
    n_swarms = cfg["n_swarms"]
    wolves_per = cfg["wolves_per_swarm"]
    T = cfg["camgwo_iters"]
    exchange_ev = cfg["exchange_every"]
    obl_ev = cfg["obl_every"]
    d = X.shape[1]

    s0 = np.clip(np.tile(warm_start, (wolves_per, 1)) + rng.normal(0, 0.05, (wolves_per, d)), 0, 1)
    s1 = sine_chaotic_init(wolves_per, d, su_scores, rng)
    s2 = np.clip(np.tile(1.0 - warm_start, (wolves_per, 1)) + rng.normal(0, 0.05, (wolves_per, d)), 0, 1)
    swarms = [s0, s1, s2]

    g_best = warm_start.copy()
    g_best_fit = fitness(binarize(warm_start, rng), X, y, seed, cfg)
    convergence = []

    for t in range(T):
        a = 2 * np.cos(np.pi * t / (2 * T))
        bests = []
        for s in range(n_swarms):
            swarms[s], a_w, a_fit = update_one_swarm(swarms[s], X, y, a, seed, cfg, rng)
            bests.append(a_w.copy())
            if a_fit < g_best_fit:
                g_best = a_w.copy()
                g_best_fit = a_fit

        if (t + 1) % obl_ev == 0:
            for s in range(n_swarms):
                swarms[s] = apply_quasi_obl(swarms[s], X, y, seed, cfg, rng)

        if (t + 1) % exchange_ev == 0:
            for s in range(n_swarms):
                fits = np.array([fitness(binarize(w, rng), X, y, seed, cfg) for w in swarms[s]])
                worst_i = int(np.argmax(fits))
                donor = (s + 1) % n_swarms
                swarms[s][worst_i] = bests[donor].copy()

        convergence.append(float(g_best_fit))
        log(f"    CAMGWO {t+1:2d}/{T} | fit={g_best_fit:.4f} | "
            f"feat={int(binarize(g_best, rng).sum())}")

    return g_best, g_best_fit, convergence


# ---------------------------------------------------------------------------
# Greedy pruning (AUC-based)
# ---------------------------------------------------------------------------
def greedy_pruning(mask, X, y, su_scores, seed, cfg, log):
    tol = cfg["prune_tol"]
    n_pass = cfg["prune_passes"]
    cur = mask.copy()
    cur_auc = auc_only(cur, X, y, seed, cfg)
    log(f"    Pruning init: feat={int(cur.sum())}  AUC={cur_auc:.4f}")
    pass_log = []
    for p in range(n_pass):
        sel = np.where(cur == 1)[0]
        if len(sel) <= 1:
            break
        order = sel[np.argsort(su_scores[sel])]  # remove low-SU first
        removed = 0
        for f in order:
            test = cur.copy()
            test[f] = 0
            if test.sum() == 0:
                continue
            test_auc = auc_only(test, X, y, seed, cfg)
            if test_auc >= cur_auc - tol:
                cur = test
                cur_auc = test_auc
                removed += 1
        pass_log.append({"pass": p + 1, "remaining": int(cur.sum()), "auc": float(cur_auc), "removed": int(removed)})
        log(f"    Pruning pass {p+1}: removed={removed}  remaining={int(cur.sum())}  AUC={cur_auc:.4f}")
        if removed == 0:
            break
    return cur, cur_auc, pass_log


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_thdoa_camgwo(X_filtered_dense: np.ndarray,
                     y: np.ndarray,
                     seed: int,
                     max_iter_thdoa: int = 40,   # v3 default
                     max_iter_camgwo: int = 40,  # v3 default
                     verbose: bool = True) -> Dict:
    """Run modified THDOA-CAMGWO on a dense filtered matrix."""
    cfg = dict(CFG_DEFAULT)
    cfg["thdoa_iters"] = max_iter_thdoa
    cfg["camgwo_iters"] = max_iter_camgwo

    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    def log(msg: str) -> None:
        if verbose:
            ts = time.strftime("%H:%M:%S")
            print(f"  [{ts}] {msg}", flush=True)

    log(f"=== THDOA-CAMGWO (seed={seed}) on dense {X_filtered_dense.shape} ===")

    # Mutual information on the filtered space (used in place of SU)
    log("Computing MI/SU on filtered space ...")
    t_su = time.time()
    su = mutual_info_classif(X_filtered_dense, y, random_state=seed)
    su = su / (su.max() + 1e-8)
    log(f"  MI computed in {time.time()-t_su:.1f}s  range=[{su.min():.4f},{su.max():.4f}]")

    timings = {}

    # Stage 1: THDOA
    log(f"[Stage 1] THDOA ({cfg['thdoa_agents']} agents x {cfg['thdoa_iters']} iters)")
    t1 = time.time()
    warm, thdoa_fit, thdoa_conv = thdoa_stage1(X_filtered_dense, y, su, seed, cfg, rng, log)
    timings["thdoa_s"] = time.time() - t1
    n_after_thdoa = int(binarize(warm, rng).sum())
    log(f"  Stage 1 done: fit={thdoa_fit:.4f} feat={n_after_thdoa} time={timings['thdoa_s']:.1f}s")

    # Stage 2: CAMGWO
    log(f"[Stage 2] CAMGWO ({cfg['n_swarms']} x {cfg['wolves_per_swarm']} wolves x {cfg['camgwo_iters']} iters)")
    t2 = time.time()
    best_wolf, camgwo_fit, camgwo_conv = camgwo_stage2(
        X_filtered_dense, y, warm, su, seed, cfg, rng, log)
    timings["camgwo_s"] = time.time() - t2
    raw_mask = binarize(best_wolf, rng)
    n_after_camgwo = int(raw_mask.sum())
    log(f"  Stage 2 done: fit={camgwo_fit:.4f} feat={n_after_camgwo} time={timings['camgwo_s']:.1f}s")

    # Stage 3: SKIPPED in v2b. Use the post-CAMGWO mask directly as the
    # final selection. We still report a CV-AUC for the unpruned mask so
    # downstream JSON fields stay populated.
    log(f"[Stage 3] SKIPPED (v2b: pruning disabled)")
    t3 = time.time()
    final_mask = raw_mask.astype(np.uint8)
    final_auc = auc_only(final_mask, X_filtered_dense, y, seed, cfg)
    pass_log = [{"pass": 0, "remaining": int(final_mask.sum()),
                 "auc": float(final_auc), "removed": 0,
                 "note": "v2b skip-pruning"}]
    timings["pruning_s"] = time.time() - t3
    n_final = int(final_mask.sum())
    log(f"  Stage 3 done: feat={n_final}  CV-AUC={final_auc:.4f}  time={timings['pruning_s']:.1f}s (skip)")

    timings["total_s"] = timings["thdoa_s"] + timings["camgwo_s"] + timings["pruning_s"]

    return {
        "selected_mask_filtered": final_mask.astype(np.uint8),
        "fitness_history": {"thdoa": thdoa_conv, "camgwo": camgwo_conv},
        "timings": timings,
        "n_features_per_stage": {
            "after_thdoa": n_after_thdoa,
            "after_camgwo": n_after_camgwo,
            "after_pruning": n_final,
        },
        "best_fitness_per_stage": {
            "thdoa": float(thdoa_fit),
            "camgwo": float(camgwo_fit),
            "pruning_auc": float(final_auc),
        },
        "pruning_passes": pass_log,
        "config": cfg,
        "seed": seed,
    }


if __name__ == "__main__":
    print("This module is imported by dorothea_pilot.py / dorothea_multiseed.py.")
