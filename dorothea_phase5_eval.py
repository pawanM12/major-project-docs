"""
Phase 5: Pilot validation on held-out set.

Tunes LightGBM with Optuna (30 trials) on three feature configurations:
  A. PILOT_OURS  : the pilot's selected features (in original 100K space)
  B. NO_SELECTION: all 100K features
  C. CHI2_5000   : the chi2-filtered 5000 features
Each tuned model is then trained on the full training set and evaluated on
the 350-sample validation set.

Saves dorothea_pilot_eval.json with all metrics and the autonomous decision.
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from dorothea_eval_utils import tune_and_eval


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
    print(f"  X_train={X_train.shape}  X_valid={X_valid.shape}")
    print(f"  y_train pos={int(y_train.sum())}  y_valid pos={int(y_valid.sum())}")

    pilot_idx = np.load("dorothea_pilot_features.npy")
    chi2_idx  = np.load("dorothea_filter_indices.npy")
    print(f"  PILOT_OURS  : {len(pilot_idx)} feats")
    print(f"  CHI2_5000   : {len(chi2_idx)} feats")
    print(f"  NO_SELECTION: {X_train.shape[1]} feats")

    metrics = {}

    print("\n[Phase 5 - A] PILOT_OURS")
    metrics["PILOT_OURS"] = tune_and_eval(
        X_train, y_train, X_valid, y_valid,
        feat_idx=pilot_idx, n_trials=30, seed=42, label="PILOT_OURS")

    print("\n[Phase 5 - C] CHI2_5000")
    metrics["CHI2_5000"] = tune_and_eval(
        X_train, y_train, X_valid, y_valid,
        feat_idx=chi2_idx, n_trials=30, seed=42, label="CHI2_5000")

    print("\n[Phase 5 - B] NO_SELECTION (all 100K)")
    metrics["NO_SELECTION"] = tune_and_eval(
        X_train, y_train, X_valid, y_valid,
        feat_idx=None, n_trials=30, seed=42, label="NO_SELECTION")

    # Decision rule. The user's master "autonomous decision rules" override
    # the Phase-5 sub-rule when delta < -0.015: instead of fully aborting we
    # run 3 seeds total to confirm the negative result is consistent.
    pilot_auc = metrics["PILOT_OURS"]["auc"]
    chi2_auc  = metrics["CHI2_5000"]["auc"]
    delta = pilot_auc - chi2_auc
    if delta >= -0.005:
        decision = {"go": True, "n_seeds": 5,
                    "rationale": f"pilot_auc {pilot_auc:.4f} >= chi2_auc {chi2_auc:.4f} - 0.005 -> 5 seeds"}
    elif delta >= -0.015:
        decision = {"go": True, "n_seeds": 3,
                    "rationale": f"pilot_auc {pilot_auc:.4f} within (-0.015,-0.005) of chi2_auc {chi2_auc:.4f} -> 3 seeds"}
    elif delta >= -0.5:
        # Master autonomous rule (pilot more than 0.01 below): 3-seed total to
        # confirm robust negative result.
        decision = {"go": True, "n_seeds": 3,
                    "rationale": (f"pilot_auc {pilot_auc:.4f} > 0.01 below chi2_auc {chi2_auc:.4f} "
                                  f"(delta {delta:+.4f}) -> 3 seeds (master autonomous rule), "
                                  "expecting wrapper-loses-to-filter conclusion")}
    else:
        decision = {"go": False, "n_seeds": 0,
                    "rationale": f"pilot_auc {pilot_auc:.4f} far below chi2_auc {chi2_auc:.4f} -> skip"}
    print(f"\n[Decision] {decision}")

    out = {
        "metrics": metrics,
        "decision": decision,
        "wall_clock_s": time.time() - t0,
    }
    with open("dorothea_pilot_eval.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Saved dorothea_pilot_eval.json  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
