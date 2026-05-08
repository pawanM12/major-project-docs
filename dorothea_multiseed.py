"""
Phase 6: Multi-seed run.

Runs the modified THDOA-CAMGWO with multiple seeds. Seed 42 is reused from
the pilot (its outputs are copied, not re-run). Subsequent seeds run
sequentially with cumulative checkpointing.
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import scipy.sparse as sp

from dorothea_thdoa_camgwo import run_thdoa_camgwo


SEEDS_FULL    = [42, 123, 456, 789, 1000]
SEEDS_REDUCED = [42, 123, 456]


def load_filtered():
    z = np.load("dorothea_data_loaded.npz")
    X = sp.csr_matrix(
        (z["X_train_data"], z["X_train_indices"], z["X_train_indptr"]),
        shape=tuple(z["X_train_shape"]),
    )
    filt = np.load("dorothea_filter_indices.npy")
    Xf = X[:, filt].toarray().astype(np.float32)
    return Xf, z["y_train"], filt


def reuse_pilot_as_seed42():
    """Copy pilot outputs into the seed-42 result files."""
    if os.path.exists("dorothea_seed_42.json"):
        return
    with open("dorothea_pilot_seed42.json", "r") as f:
        rec = json.load(f)
    with open("dorothea_seed_42.json", "w") as f:
        json.dump(rec, f, indent=2)
    shutil.copyfile("dorothea_pilot_features.npy", "dorothea_seed_42_features.npy")
    print("  Reused pilot output as seed 42 result.")


def run_seed(seed: int, Xf: np.ndarray, y: np.ndarray, filt: np.ndarray,
             max_iter_thdoa: int = 20, max_iter_camgwo: int = 20):
    t0 = time.time()
    print(f"\n=== Seed {seed} starting at {time.strftime('%H:%M:%S')} ===")
    out = run_thdoa_camgwo(Xf, y, seed=seed,
                           max_iter_thdoa=max_iter_thdoa,
                           max_iter_camgwo=max_iter_camgwo,
                           verbose=True)
    mask_f = out["selected_mask_filtered"]
    sel_filtered = np.where(mask_f == 1)[0]
    sel_original = filt[sel_filtered]
    rec = {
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
    with open(f"dorothea_seed_{seed}.json", "w") as f:
        json.dump(rec, f, indent=2)
    np.save(f"dorothea_seed_{seed}_features.npy", sel_original)
    print(f"=== Seed {seed} complete in {(time.time()-t0)/60:.1f} min, "
          f"selected {int(mask_f.sum())} features, "
          f"final CV-AUC {out['best_fitness_per_stage']['pruning_auc']:.4f} ===")
    return rec


def cumulative_checkpoint(records):
    with open("dorothea_multiseed_partial.json", "w") as f:
        json.dump({"completed_seeds": [r["seed"] for r in records],
                   "records": records}, f, indent=2)


def main():
    # Read decision from Phase 5
    with open("dorothea_pilot_eval.json", "r") as f:
        decision = json.load(f)["decision"]
    if not decision["go"]:
        print(f"  Phase 6 SKIPPED: {decision['rationale']}")
        sys.exit(0)
    n_seeds = decision["n_seeds"]
    seeds = SEEDS_FULL[:n_seeds] if n_seeds == 5 else SEEDS_REDUCED[:n_seeds]
    print(f"  Phase 6: running seeds {seeds}  (decision: {decision['rationale']})")

    # Optional iteration override (set by env if pilot was slow)
    max_iter = int(os.environ.get("DOROTHEA_MAX_ITER", "20"))
    print(f"  max_iter (THDOA & CAMGWO) = {max_iter}")

    Xf, y, filt = load_filtered()
    print(f"  X_filtered={Xf.shape}")

    reuse_pilot_as_seed42()
    with open("dorothea_seed_42.json", "r") as f:
        records = [json.load(f)]
    cumulative_checkpoint(records)
    print(f"  Reused seed 42; running remaining {len(seeds) - 1} seeds.")

    t_total = time.time()
    for s in seeds:
        if s == 42:
            continue
        rec = run_seed(s, Xf, y, filt, max_iter_thdoa=max_iter, max_iter_camgwo=max_iter)
        records.append(rec)
        cumulative_checkpoint(records)
    print(f"\n[Phase 6] Total wall: {(time.time()-t_total)/60:.1f} min for {len(seeds)} seeds")


if __name__ == "__main__":
    main()
