"""
v2 multi-seed driver.

Usage:
    python3 dorothea_v2_multiseed.py {v2a|v2b}

Imports the requested algorithm module and runs seeds 42, 123, 456.
Outputs:
    dorothea_{tag}_seed_{seed}.json
    dorothea_{tag}_seed_{seed}_features.npy
in the current working directory. The caller is responsible for copying to
the main directory.
"""
import importlib
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp


SEEDS = [42, 123, 456]


def load_filtered():
    z = np.load("dorothea_data_loaded.npz")
    X = sp.csr_matrix(
        (z["X_train_data"], z["X_train_indices"], z["X_train_indptr"]),
        shape=tuple(z["X_train_shape"]),
    )
    filt = np.load("dorothea_filter_indices.npy")
    Xf = X[:, filt].toarray().astype(np.float32)
    return Xf, z["y_train"], filt


def run_seed(mod, seed: int, Xf: np.ndarray, y: np.ndarray, filt: np.ndarray, tag: str):
    np.random.seed(seed)
    t0 = time.time()
    print(f"\n=== [{tag}] Seed {seed} starting at {time.strftime('%H:%M:%S')} ===", flush=True)
    out = mod.run_thdoa_camgwo(Xf, y, seed=seed,
                               max_iter_thdoa=20, max_iter_camgwo=20, verbose=True)
    mask_f = out["selected_mask_filtered"]
    sel_filtered = np.where(mask_f == 1)[0]
    sel_original = filt[sel_filtered]
    rec = {
        "tag": tag,
        "seed": seed,
        "n_features_filtered": int(Xf.shape[1]),
        "n_features_per_stage": out["n_features_per_stage"],
        "best_fitness_per_stage": out["best_fitness_per_stage"],
        "timings_s": out["timings"],
        "fitness_history": out["fitness_history"],
        "pruning_passes": out["pruning_passes"],
        "n_selected_final": int(mask_f.sum()),
        "wall_clock_s": time.time() - t0,
    }
    fn_json = f"dorothea_{tag}_seed_{seed}.json"
    fn_npy = f"dorothea_{tag}_seed_{seed}_features.npy"
    with open(fn_json, "w") as f:
        json.dump(rec, f, indent=2)
    np.save(fn_npy, sel_original)
    print(f"=== [{tag}] Seed {seed} done in {(time.time()-t0)/60:.1f} min, "
          f"selected {int(mask_f.sum())} features (after THDOA "
          f"{out['n_features_per_stage'].get('after_thdoa')}, "
          f"after CAMGWO {out['n_features_per_stage'].get('after_camgwo')}, "
          f"after pruning {out['n_features_per_stage'].get('after_pruning')}) "
          f"final CV-AUC {out['best_fitness_per_stage']['pruning_auc']:.4f} ===", flush=True)

    # Degenerate check
    n = int(mask_f.sum())
    if n == 0 or n > 2000:
        print(f"STOP: degenerate selection size n={n}", flush=True)
        sys.exit(2)
    return rec


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("v2a", "v2b"):
        print("usage: dorothea_v2_multiseed.py {v2a|v2b}")
        sys.exit(1)
    tag = sys.argv[1]
    mod_name = f"dorothea_thdoa_camgwo_{tag}"
    mod = importlib.import_module(mod_name)
    print(f"Loaded module {mod_name}")

    Xf, y, filt = load_filtered()
    print(f"X_filtered={Xf.shape} y_pos={int(y.sum())}/{len(y)}")

    records = []
    t_total = time.time()
    for s in SEEDS:
        rec = run_seed(mod, s, Xf, y, filt, tag=tag)
        records.append(rec)
        with open(f"dorothea_{tag}_multiseed_partial.json", "w") as f:
            json.dump({"tag": tag, "completed_seeds": [r["seed"] for r in records],
                       "records": records}, f, indent=2)
    print(f"\n[{tag}] Total wall: {(time.time()-t_total)/60:.1f} min for {len(SEEDS)} seeds", flush=True)


if __name__ == "__main__":
    main()
