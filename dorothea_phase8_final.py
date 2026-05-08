"""
Phase 8: Final evaluation on validation set.

Configurations:
  1. NO_SELECTION (all 100K)
  2. CHI2_5000     (the chi2-filtered 5000 features)
  3. CONSENSUS_K1  (union of all seed selections)
  4. CONSENSUS_K2  (selected in >=2 seeds)
  5. CONSENSUS_K3  (selected in >=3 seeds, only if multi-seed had >=3 seeds)

Each is tuned with Optuna (40 trials), trained on the full training set, and
evaluated on the 350-sample validation set.

Saves dorothea_final_results.json with metrics + a Markdown comparison table.
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from dorothea_eval_utils import tune_and_eval


N_TRIALS = 40


def load_all():
    z = np.load("dorothea_data_loaded.npz")
    X_train = sp.csr_matrix(
        (z["X_train_data"], z["X_train_indices"], z["X_train_indptr"]),
        shape=tuple(z["X_train_shape"]),
    )
    X_valid = sp.csr_matrix(
        (z["X_valid_data"], z["X_valid_indices"], z["X_valid_indptr"]),
        shape=tuple(z["X_valid_shape"]),
    )
    return X_train, X_valid, z["y_train"], z["y_valid"]


def md_table(rows):
    cols = ["label", "n_features", "auc", "balanced_acc", "accuracy", "f1", "mcc",
            "tp", "fp", "tn", "fn", "best_cv_auc"]
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *body])


def main():
    t0 = time.time()
    X_train, X_valid, y_train, y_valid = load_all()
    chi2_idx = np.load("dorothea_filter_indices.npy")
    k1 = np.load("dorothea_consensus_k1.npy")
    k2 = np.load("dorothea_consensus_k2.npy")
    k3 = np.load("dorothea_consensus_k3.npy") if os.path.exists("dorothea_consensus_k3.npy") else None
    print(f"  CHI2_5000   : {len(chi2_idx)}")
    print(f"  CONSENSUS_K1: {len(k1)}")
    print(f"  CONSENSUS_K2: {len(k2)}")
    if k3 is not None:
        print(f"  CONSENSUS_K3: {len(k3)}")

    configs = [("CHI2_5000", chi2_idx)]
    if len(k1) > 0:
        configs.append(("CONSENSUS_K1", k1))
    if len(k2) > 0:
        configs.append(("CONSENSUS_K2", k2))
    if k3 is not None and len(k3) > 0:
        configs.append(("CONSENSUS_K3", k3))
    # NO_SELECTION last; biggest feature space, slowest
    configs.append(("NO_SELECTION", None))

    rows = []
    for label, idx in configs:
        print(f"\n[Phase 8] {label}")
        m = tune_and_eval(
            X_train, y_train, X_valid, y_valid,
            feat_idx=idx, n_trials=N_TRIALS, seed=42, label=label)
        rows.append(m)
        with open("dorothea_final_results.json", "w") as f:
            json.dump({"results": rows, "wall_clock_s": time.time() - t0}, f, indent=2)

    md = md_table(rows)
    with open("dorothea_final_results.md", "w") as f:
        f.write(md + "\n")
    print("\n" + md)
    print(f"\n[Phase 8] Total wall: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
