"""
v3 multi-seed driver. Uses chi2-10000 filtered space and v3 algorithm settings.

Outputs (in CWD):
    dorothea_v3_seed_{seed}.json
    dorothea_v3_seed_{seed}_features.npy
    dorothea_v3_multiseed_partial.json (cumulative)
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

import dorothea_thdoa_camgwo_v3 as v3


SEEDS = [42, 123, 456]
MAX_ITER_THDOA = 40
MAX_ITER_CAMGWO = 40


def load_filtered():
    z = np.load("dorothea_data_loaded.npz")
    X = sp.csr_matrix(
        (z["X_train_data"], z["X_train_indices"], z["X_train_indptr"]),
        shape=tuple(z["X_train_shape"]),
    )
    filt = np.load("dorothea_filter_indices_10k.npy")
    Xf = X[:, filt].toarray().astype(np.float32)
    return Xf, z["y_train"], filt


def run_seed(seed: int, Xf: np.ndarray, y: np.ndarray, filt: np.ndarray):
    np.random.seed(seed)
    t0 = time.time()
    print(f"\n=== [v3] Seed {seed} starting at {time.strftime('%H:%M:%S')} "
          f"(X_f {Xf.shape}, iters {MAX_ITER_THDOA}/{MAX_ITER_CAMGWO}) ===", flush=True)
    out = v3.run_thdoa_camgwo(Xf, y, seed=seed,
                              max_iter_thdoa=MAX_ITER_THDOA,
                              max_iter_camgwo=MAX_ITER_CAMGWO,
                              verbose=True)
    mask_f = out["selected_mask_filtered"]
    sel_filtered = np.where(mask_f == 1)[0]
    sel_original = filt[sel_filtered]

    n = int(mask_f.sum())
    rec = {
        "tag": "v3",
        "seed": seed,
        "n_features_filtered_input": int(Xf.shape[1]),
        "n_features_per_stage": out["n_features_per_stage"],
        "best_fitness_per_stage": out["best_fitness_per_stage"],
        "timings_s": out["timings"],
        "fitness_history": out["fitness_history"],
        "pruning_passes": out["pruning_passes"],
        "n_selected_final": n,
        "wall_clock_s": time.time() - t0,
    }
    fn_json = f"dorothea_v3_seed_{seed}.json"
    fn_npy = f"dorothea_v3_seed_{seed}_features.npy"
    with open(fn_json, "w") as f:
        json.dump(rec, f, indent=2)
    np.save(fn_npy, sel_original)

    npe = out["n_features_per_stage"]
    print(f"=== [v3] Seed {seed} done in {(time.time()-t0)/60:.1f} min, "
          f"selected {n} features (after THDOA {npe.get('after_thdoa')}, "
          f"after CAMGWO {npe.get('after_camgwo')}, after pruning {npe.get('after_pruning')}) "
          f"final CV-AUC {out['best_fitness_per_stage']['pruning_auc']:.4f} ===", flush=True)

    if n < 100 or n > 5000:
        print(f"STOP: degenerate selection size n={n}", flush=True)
        sys.exit(2)
    if (time.time() - t0) > 50 * 60:
        print(f"STOP: seed exceeded 50 min budget", flush=True)
        sys.exit(2)
    return rec


def main():
    Xf, y, filt = load_filtered()
    print(f"v3 filter input: X_f={Xf.shape} y_pos={int(y.sum())}/{len(y)}")

    records = []
    t_total = time.time()
    for s in SEEDS:
        rec = run_seed(s, Xf, y, filt)
        records.append(rec)
        with open("dorothea_v3_multiseed_partial.json", "w") as f:
            json.dump({"tag": "v3", "completed_seeds": [r["seed"] for r in records],
                       "records": records}, f, indent=2)
    print(f"\n[v3] Total wall: {(time.time()-t_total)/60:.1f} min for {len(SEEDS)} seeds", flush=True)


if __name__ == "__main__":
    main()
