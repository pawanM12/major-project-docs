"""
v2 evaluation on validation set.

Evaluates 4 new feature-set configurations with Optuna-tuned LightGBM:
    v2a_CONSENSUS_K1, v2a_CONSENSUS_K2,
    v2b_CONSENSUS_K1, v2b_CONSENSUS_K2

Reuses CHI2_5000 and v1_CONSENSUS_K1 from dorothea_final_results.json
(no re-tuning).

Saves dorothea_v2_final_results.json with merged rows.
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from dorothea_eval_utils import tune_and_eval


N_TRIALS = 40
SEED = 42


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


def main():
    t0 = time.time()
    X_train, X_valid, y_train, y_valid = load_all()

    # Load existing results
    with open("dorothea_final_results.json") as f:
        v1_final = json.load(f)
    by_label = {r["label"]: r for r in v1_final["results"]}
    chi2_row = dict(by_label["CHI2_5000"]); chi2_row["label"] = "CHI2_5000"
    v1_k1_row = dict(by_label["CONSENSUS_K1"]); v1_k1_row["label"] = "v1_CONSENSUS_K1"

    rows = [chi2_row, v1_k1_row]

    # Load v2 consensus selections
    new_configs = []
    for tag in ("v2a", "v2b"):
        for k in (1, 2):
            path = f"dorothea_{tag}_consensus_k{k}.npy"
            if not os.path.exists(path):
                print(f"WARN: {path} missing, skipping")
                continue
            idx = np.load(path)
            if len(idx) == 0:
                print(f"WARN: {path} empty, skipping")
                continue
            new_configs.append((f"{tag}_CONSENSUS_K{k}", idx))

    for label, idx in new_configs:
        print(f"\n[v2 eval] {label}  ({len(idx)} feats)")
        m = tune_and_eval(
            X_train, y_train, X_valid, y_valid,
            feat_idx=idx, n_trials=N_TRIALS, seed=SEED, label=label)
        rows.append(m)
        with open("dorothea_v2_final_results.json", "w") as f:
            json.dump({"results": rows, "wall_clock_s": time.time() - t0,
                       "n_trials": N_TRIALS, "seed": SEED}, f, indent=2)

    cols = ["label", "n_features", "auc", "balanced_acc", "accuracy",
            "f1", "mcc", "tp", "fp", "tn", "fn", "best_cv_auc"]
    head = "| " + " | ".join(cols) + " |"
    sep  = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v) if v is not None else "—")
        body.append("| " + " | ".join(cells) + " |")
    md = "\n".join([head, sep, *body])
    with open("dorothea_v2_final_results.md", "w") as f:
        f.write(md + "\n")
    print("\n" + md)
    print(f"\n[Phase 7] Total wall: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
