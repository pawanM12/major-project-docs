"""
Shared evaluation utilities for Dorothea phases 5 & 8.

Tunes a LightGBM with Optuna over (n_estimators, learning_rate, num_leaves,
min_child_samples, reg_alpha, reg_lambda) using StratifiedKFold(3) AUC on
training data, then trains a final model on the full training set with the
best params and reports validation metrics.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import optuna
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    matthews_corrcoef, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _select(X, idx_or_mask):
    if idx_or_mask is None:
        return X
    if hasattr(X, "tocsc"):  # sparse
        if idx_or_mask.dtype == bool:
            cols = np.where(idx_or_mask)[0]
        else:
            cols = np.asarray(idx_or_mask)
        return X[:, cols]
    if idx_or_mask.dtype == bool:
        return X[:, idx_or_mask]
    return X[:, np.asarray(idx_or_mask)]


def tune_and_eval(X_train, y_train, X_valid, y_valid,
                  feat_idx: Optional[np.ndarray] = None,
                  n_trials: int = 30, seed: int = 42, label: str = "config",
                  verbose: bool = True):
    """Tune LightGBM with Optuna on training set and evaluate on validation set.

    feat_idx: array of column indices (in original 100K space) to keep, or None.
    """
    Xtr = _select(X_train, feat_idx)
    Xva = _select(X_valid, feat_idx)
    n_feat = Xtr.shape[1]
    if hasattr(Xtr, "toarray"):
        Xtr_dense = Xtr.toarray().astype(np.float32) if n_feat <= 20000 else Xtr
        Xva_dense = Xva.toarray().astype(np.float32) if n_feat <= 20000 else Xva
    else:
        Xtr_dense = Xtr
        Xva_dense = Xva

    if verbose:
        print(f"  [{label}] tuning  X_train={Xtr.shape}  X_valid={Xva.shape}")

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 600),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves":        trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        }
        aucs = []
        for tr, te in skf.split(Xtr_dense, y_train):
            clf = lgb.LGBMClassifier(
                **params, class_weight="balanced",
                n_jobs=2, verbose=-1, random_state=seed,
            )
            if hasattr(Xtr_dense, "toarray"):  # still sparse
                clf.fit(Xtr_dense[tr].toarray().astype(np.float32), y_train[tr])
                p = clf.predict_proba(Xtr_dense[te].toarray().astype(np.float32))[:, 1]
            else:
                clf.fit(Xtr_dense[tr], y_train[tr])
                p = clf.predict_proba(Xtr_dense[te])[:, 1]
            aucs.append(roc_auc_score(y_train[te], p))
        return float(np.mean(aucs))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = study.best_params
    best_cv_auc = float(study.best_value)
    if verbose:
        print(f"  [{label}] best CV-AUC={best_cv_auc:.4f}  params={best_params}")

    # Train final model on full training set
    clf = lgb.LGBMClassifier(
        **best_params, class_weight="balanced",
        n_jobs=2, verbose=-1, random_state=seed,
    )
    if hasattr(Xtr_dense, "toarray"):
        Xtr_full = Xtr_dense.toarray().astype(np.float32)
        Xva_full = Xva_dense.toarray().astype(np.float32)
    else:
        Xtr_full = Xtr_dense
        Xva_full = Xva_dense
    clf.fit(Xtr_full, y_train)

    p_va = clf.predict_proba(Xva_full)[:, 1]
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
        "best_cv_auc":   best_cv_auc,
        "best_params":   best_params,
    }
    if verbose:
        print(f"  [{label}] valid AUC={metrics['auc']:.4f} "
              f"BAcc={metrics['balanced_acc']:.4f} F1={metrics['f1']:.4f} "
              f"MCC={metrics['mcc']:.4f}  TP={tp} FP={fp} TN={tn} FN={fn}")
    return metrics
