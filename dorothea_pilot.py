"""
Phase 4: Pilot run with seed=42 on the chi2-filtered 5000-dim Dorothea matrix.

Saves dorothea_pilot_seed42.json (timing + convergence) and
dorothea_pilot_features.npy (selected feature indices in original 100K space).
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from dorothea_thdoa_camgwo import run_thdoa_camgwo


def load_filtered():
    z = np.load("dorothea_data_loaded.npz")
    X = sp.csr_matrix(
        (z["X_train_data"], z["X_train_indices"], z["X_train_indptr"]),
        shape=tuple(z["X_train_shape"]),
    )
    y = z["y_train"]
    filt = np.load("dorothea_filter_indices.npy")
    Xf = X[:, filt].toarray().astype(np.float32)
    return Xf, y, filt


def main():
    seed = 42
    t0 = time.time()
    print(f"[Phase 4] Pilot seed={seed}  start={time.strftime('%H:%M:%S')}")

    Xf, y, filt = load_filtered()
    print(f"  Filtered X: {Xf.shape} (mem {Xf.nbytes/1e6:.1f}MB)")
    print(f"  y: shape={y.shape}  pos={int(y.sum())}/{len(y)}")

    np.random.seed(seed)
    out = run_thdoa_camgwo(Xf, y, seed=seed,
                           max_iter_thdoa=20, max_iter_camgwo=20, verbose=True)

    mask_f = out["selected_mask_filtered"]
    sel_filtered = np.where(mask_f == 1)[0]
    sel_original = filt[sel_filtered]

    n_sel = int(mask_f.sum())
    final_auc = out["best_fitness_per_stage"]["pruning_auc"]
    print(f"\n  Final: features={n_sel}  CV-AUC={final_auc:.4f}")

    # Verifications
    if not (0 < n_sel < 1000):
        print(f"  WARN: n_sel={n_sel} outside (0, 1000)")
    if final_auc < 0.7:
        print(f"  WARN: final CV-AUC={final_auc:.4f} < 0.7 (sanity)")

    record = {
        "seed": seed,
        "n_features_filtered": int(Xf.shape[1]),
        "n_features_per_stage": out["n_features_per_stage"],
        "best_fitness_per_stage": out["best_fitness_per_stage"],
        "timings_s": out["timings"],
        "fitness_history": out["fitness_history"],
        "pruning_passes": out["pruning_passes"],
        "n_selected_final": n_sel,
        "wall_clock_s": time.time() - t0,
    }
    with open("dorothea_pilot_seed42.json", "w") as f:
        json.dump(record, f, indent=2)
    np.save("dorothea_pilot_features.npy", sel_original)
    print(f"  Saved dorothea_pilot_seed42.json and dorothea_pilot_features.npy")
    print(f"[Phase 4] Wall clock: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
