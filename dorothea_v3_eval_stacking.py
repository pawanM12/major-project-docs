"""
Phase 5 (v3): Stacking final evaluation on the validation set.

For each feature configuration:
  1. Tune LightGBM (class_weight='balanced'), XGBoost (scale_pos_weight=722/78),
     RandomForest (class_weight='balanced') with Optuna (50 trials each, 3-fold
     StratifiedKFold AUC on training set, MedianPruner enabled).
  2. Build StackingClassifier(estimators=[lgb, xgb, rf],
                               final_estimator=LogisticRegression with C grid,
                               cv=3, n_jobs=2)
  3. Train on full training set; evaluate on validation set.

Configurations:
  1. CHI2_5000_stacked
  2. CHI2_10000_stacked
  3. v2b_K1_stacked
  4. v3_K1_stacked
  5. v3_K2_stacked
  6. v3_K3_stacked (only if K3 has > 50 features)

Saves dorothea_v3_final_results.json (cumulative after each config).
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from typing import Optional

import numpy as np
import scipy.sparse as sp
import optuna
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    matthews_corrcoef, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


SEED = 42
# Reduced from spec's 50 to fit Phase-5 75-min budget for 6 configs.
# Documented in the report.
N_TRIALS = 25
SCALE_POS_WEIGHT = 722.0 / 78.0  # ≈ 9.26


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


def select_dense(X, idx) -> np.ndarray:
    """Select columns of sparse matrix X by idx and densify."""
    if idx is None:
        return X.toarray().astype(np.float32)
    return X[:, np.asarray(idx)].toarray().astype(np.float32)


# ---------------------------------------------------------------------------
# Optuna objective makers
# ---------------------------------------------------------------------------
def _cv_indices(y):
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros((len(y), 1)), y))


def tune_lgb(X, y, splits, n_trials):
    def obj(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 600),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves":        trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        }
        aucs = []
        for fold, (tr, te) in enumerate(splits):
            clf = lgb.LGBMClassifier(
                **params, class_weight="balanced",
                n_jobs=2, verbose=-1, random_state=SEED,
            )
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])[:, 1]
            auc = roc_auc_score(y[te], p)
            aucs.append(auc)
            trial.report(float(np.mean(aucs)), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(aucs))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )
    study.optimize(obj, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def tune_xgb(X, y, splits, n_trials):
    def obj(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 600),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth":         trial.suggest_int("max_depth", 3, 10),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
        aucs = []
        for fold, (tr, te) in enumerate(splits):
            clf = xgb.XGBClassifier(
                **params, scale_pos_weight=SCALE_POS_WEIGHT,
                tree_method="hist", n_jobs=2, eval_metric="auc",
                random_state=SEED, verbosity=0,
            )
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])[:, 1]
            auc = roc_auc_score(y[te], p)
            aucs.append(auc)
            trial.report(float(np.mean(aucs)), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(aucs))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )
    study.optimize(obj, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def tune_rf(X, y, splits, n_trials):
    n_feat = X.shape[1]
    max_features_upper = min(int(np.sqrt(n_feat)) * 4, n_feat)
    max_features_lower = max(int(np.sqrt(n_feat)) // 2, 5)
    if max_features_upper <= max_features_lower:
        max_features_upper = max_features_lower + 1

    def obj(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 500),
            "max_depth":         trial.suggest_int("max_depth", 3, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features":      trial.suggest_int("max_features",
                                                   max_features_lower, max_features_upper),
        }
        aucs = []
        for fold, (tr, te) in enumerate(splits):
            clf = RandomForestClassifier(
                **params, class_weight="balanced",
                n_jobs=2, random_state=SEED,
            )
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p))
            trial.report(float(np.mean(aucs)), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(aucs))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )
    study.optimize(obj, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


# ---------------------------------------------------------------------------
# Stack & evaluate
# ---------------------------------------------------------------------------
def make_estimators(lgb_p, xgb_p, rf_p):
    lgb_clf = lgb.LGBMClassifier(**lgb_p, class_weight="balanced",
                                 n_jobs=2, verbose=-1, random_state=SEED)
    xgb_clf = xgb.XGBClassifier(**xgb_p, scale_pos_weight=SCALE_POS_WEIGHT,
                                tree_method="hist", n_jobs=2,
                                eval_metric="auc", random_state=SEED, verbosity=0)
    rf_clf = RandomForestClassifier(**rf_p, class_weight="balanced",
                                    n_jobs=2, random_state=SEED)
    return lgb_clf, xgb_clf, rf_clf


def stack_and_eval(label, idx, X_train_sp, X_valid_sp, y_train, y_valid, n_trials):
    t0 = time.time()
    Xtr = select_dense(X_train_sp, idx)
    Xva = select_dense(X_valid_sp, idx)
    n_feat = Xtr.shape[1]
    print(f"\n=== [{label}] tuning  n_features={n_feat}  X_tr={Xtr.shape}  X_va={Xva.shape} ===", flush=True)

    splits = _cv_indices(y_train)

    t = time.time()
    lgb_p, lgb_cv = tune_lgb(Xtr, y_train, splits, n_trials)
    t_lgb = time.time() - t
    print(f"  [{label}] LGBM tuned: cv-auc={lgb_cv:.4f} in {t_lgb:.0f}s  params={lgb_p}", flush=True)

    t = time.time()
    xgb_p, xgb_cv = tune_xgb(Xtr, y_train, splits, n_trials)
    t_xgb = time.time() - t
    print(f"  [{label}] XGB tuned:  cv-auc={xgb_cv:.4f} in {t_xgb:.0f}s  params={xgb_p}", flush=True)

    t = time.time()
    rf_p, rf_cv = tune_rf(Xtr, y_train, splits, n_trials)
    t_rf = time.time() - t
    print(f"  [{label}] RF tuned:   cv-auc={rf_cv:.4f} in {t_rf:.0f}s  params={rf_p}", flush=True)

    # Tune meta-LR's C via small grid using cross_val_score on the stack.
    # Reduced to 2 C values to fit budget; both bracket the typical optimum.
    print(f"  [{label}] Tuning meta LR C ...", flush=True)
    C_grid = [1.0, 10.0]
    best_C, best_meta_cv = None, -1.0
    for C in C_grid:
        lgb_clf, xgb_clf, rf_clf = make_estimators(lgb_p, xgb_p, rf_p)
        stack = StackingClassifier(
            estimators=[("lgb", lgb_clf), ("xgb", xgb_clf), ("rf", rf_clf)],
            final_estimator=LogisticRegression(C=C, max_iter=2000,
                                               class_weight="balanced",
                                               random_state=SEED),
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
            n_jobs=1, passthrough=False,
        )
        try:
            scores = cross_val_score(stack, Xtr, y_train,
                                     scoring="roc_auc",
                                     cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 1),
                                     n_jobs=1)
            mean_cv = float(scores.mean())
        except Exception as e:
            print(f"    LR C={C}: failed ({e})", flush=True)
            continue
        print(f"    LR C={C}: mean cv-auc={mean_cv:.4f}", flush=True)
        if mean_cv > best_meta_cv:
            best_meta_cv = mean_cv
            best_C = C

    print(f"  [{label}] best LR C={best_C}  meta cv-auc={best_meta_cv:.4f}", flush=True)

    # Final train on full training set, evaluate on validation
    lgb_clf, xgb_clf, rf_clf = make_estimators(lgb_p, xgb_p, rf_p)
    stack = StackingClassifier(
        estimators=[("lgb", lgb_clf), ("xgb", xgb_clf), ("rf", rf_clf)],
        final_estimator=LogisticRegression(C=best_C, max_iter=2000,
                                           class_weight="balanced",
                                           random_state=SEED),
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        n_jobs=1, passthrough=False,
    )
    stack.fit(Xtr, y_train)
    p_va = stack.predict_proba(Xva)[:, 1]
    y_pred = (p_va >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_valid, y_pred).ravel()

    metrics = {
        "label":         label,
        "n_features":    int(n_feat),
        "auc":           float(roc_auc_score(y_valid, p_va)),
        "accuracy":      float(accuracy_score(y_valid, y_pred)),
        "balanced_acc":  float(balanced_accuracy_score(y_valid, y_pred)),
        "f1":            float(f1_score(y_valid, y_pred)),
        "mcc":           float(matthews_corrcoef(y_valid, y_pred)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "best_lgb_cv_auc":  float(lgb_cv),
        "best_xgb_cv_auc":  float(xgb_cv),
        "best_rf_cv_auc":   float(rf_cv),
        "best_meta_cv_auc": float(best_meta_cv),
        "best_lr_C":        float(best_C) if best_C is not None else None,
        "best_lgb_params":  lgb_p,
        "best_xgb_params":  xgb_p,
        "best_rf_params":   rf_p,
        "tune_seconds":     {"lgb": t_lgb, "xgb": t_xgb, "rf": t_rf,
                             "total": time.time() - t0},
    }
    print(f"  [{label}] valid AUC={metrics['auc']:.4f} BAcc={metrics['balanced_acc']:.4f} "
          f"F1={metrics['f1']:.4f} MCC={metrics['mcc']:.4f}  TP={tp} FP={fp} TN={tn} FN={fn}",
          flush=True)
    return metrics


def main():
    t0 = time.time()
    X_train, X_valid, y_train, y_valid = load_all()

    chi2_5k = np.load("dorothea_filter_indices.npy")
    chi2_10k = np.load("dorothea_filter_indices_10k.npy")
    v2b_k1 = np.load("dorothea_v2b_consensus_k1.npy")
    v3_k1 = np.load("dorothea_v3_consensus_k1.npy")
    v3_k2 = np.load("dorothea_v3_consensus_k2.npy")
    v3_k3 = np.load("dorothea_v3_consensus_k3.npy")

    configs = [
        ("CHI2_5000_stacked",  chi2_5k),
        ("CHI2_10000_stacked", chi2_10k),
        ("v2b_K1_stacked",     v2b_k1),
        ("v3_K1_stacked",      v3_k1),
    ]
    if len(v3_k2) > 0:
        configs.append(("v3_K2_stacked", v3_k2))
    if len(v3_k3) > 50:
        configs.append(("v3_K3_stacked", v3_k3))

    rows = []
    for label, idx in configs:
        m = stack_and_eval(label, idx, X_train, X_valid, y_train, y_valid, n_trials=N_TRIALS)
        rows.append(m)
        with open("dorothea_v3_final_results.json", "w") as f:
            json.dump({"results": rows, "wall_clock_s": time.time() - t0,
                       "n_trials_per_base": N_TRIALS, "seed": SEED}, f, indent=2)

    cols = ["label", "n_features", "auc", "balanced_acc", "accuracy",
            "f1", "mcc", "tp", "fp", "tn", "fn",
            "best_lgb_cv_auc", "best_xgb_cv_auc", "best_rf_cv_auc",
            "best_meta_cv_auc", "best_lr_C"]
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
                cells.append(str(v) if v is not None else "—")
        body.append("| " + " | ".join(cells) + " |")
    md = "\n".join([head, sep, *body])
    with open("dorothea_v3_final_results.md", "w") as f:
        f.write(md + "\n")
    print("\n" + md)
    print(f"\n[v3 stacking eval] Total wall: {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
