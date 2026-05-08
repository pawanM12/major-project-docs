"""
Phase 1B: Train a Dorothea bundle on the v3 K1 consensus features (6,393).

Tries stacking (LGB+XGB+RF -> LR) with 15 Optuna trials per base. Falls back
to a single Optuna-tuned LightGBM if the stacking path exceeds 20 minutes
or fails for any reason.

Saves demo_dorothea_model.pkl. Writes demo_dorothea_train_log.txt.
"""
import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import scipy.sparse as sp
import optuna
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


SEED = 42
N_TRIALS = 15            # per base estimator in stacking path
N_TRIALS_FALLBACK = 25
SCALE_POS_WEIGHT = 722.0 / 78.0
STACKING_BUDGET_S = 20 * 60   # 20 min hard cap for stacking attempt


def load_train():
    z = np.load("dorothea_data_loaded.npz")
    X = sp.csr_matrix(
        (z["X_train_data"], z["X_train_indices"], z["X_train_indptr"]),
        shape=tuple(z["X_train_shape"]),
    )
    return X, z["y_train"], z["X_valid_data"], z["X_valid_indices"], z["X_valid_indptr"], tuple(z["X_valid_shape"]), z["y_valid"]


def load_valid_first_row(k1_indices):
    z = np.load("dorothea_data_loaded.npz")
    Xv = sp.csr_matrix(
        (z["X_valid_data"], z["X_valid_indices"], z["X_valid_indptr"]),
        shape=tuple(z["X_valid_shape"]),
    )
    yv = z["y_valid"]
    return Xv[:, k1_indices].toarray().astype(np.float32), yv


def cv_splits(y):
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros((len(y), 1)), y))


def tune_lgb(X, y, splits, n_trials):
    def obj(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 127),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 50),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        )
        aucs = []
        for fold, (tr, te) in enumerate(splits):
            clf = lgb.LGBMClassifier(**params, class_weight="balanced",
                                     n_jobs=2, verbose=-1, random_state=SEED)
            clf.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
            trial.report(float(np.mean(aucs)), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=1))
    study.optimize(obj, n_trials=n_trials)
    return study.best_params, float(study.best_value)


def tune_xgb(X, y, splits, n_trials):
    def obj(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        )
        aucs = []
        for fold, (tr, te) in enumerate(splits):
            clf = xgb.XGBClassifier(**params, scale_pos_weight=SCALE_POS_WEIGHT,
                                    tree_method="hist", n_jobs=2,
                                    eval_metric="auc", random_state=SEED, verbosity=0)
            clf.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
            trial.report(float(np.mean(aucs)), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=1))
    study.optimize(obj, n_trials=n_trials)
    return study.best_params, float(study.best_value)


def tune_rf(X, y, splits, n_trials):
    n_feat = X.shape[1]
    upper = min(int(np.sqrt(n_feat)) * 4, n_feat)
    lower = max(int(np.sqrt(n_feat)) // 2, 5)
    if upper <= lower: upper = lower + 1

    def obj(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 400),
            max_depth=trial.suggest_int("max_depth", 3, 30),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_int("max_features", lower, upper),
        )
        aucs = []
        for fold, (tr, te) in enumerate(splits):
            clf = RandomForestClassifier(**params, class_weight="balanced",
                                         n_jobs=2, random_state=SEED)
            clf.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
            trial.report(float(np.mean(aucs)), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=1))
    study.optimize(obj, n_trials=n_trials)
    return study.best_params, float(study.best_value)


def main():
    t0 = time.time()
    print(f"[dorothea] start {time.strftime('%H:%M:%S')}", flush=True)

    z = np.load("dorothea_data_loaded.npz")
    X_train_sp = sp.csr_matrix(
        (z["X_train_data"], z["X_train_indices"], z["X_train_indptr"]),
        shape=tuple(z["X_train_shape"]),
    )
    y_train = z["y_train"]
    k1 = np.load("dorothea_v3_consensus_k1.npy")
    print(f"[dorothea] X_train sparse {X_train_sp.shape}, k1 {k1.shape}", flush=True)

    X_sub = X_train_sp[:, k1].toarray().astype(np.float32)
    print(f"[dorothea] X_sub dense {X_sub.shape}, mem {X_sub.nbytes / 1e6:.1f} MB", flush=True)

    splits = cv_splits(y_train)
    is_stacking = False
    final_model = None
    metadata = {}

    try:
        t_attempt = time.time()
        print(f"[dorothea] STACKING attempt (budget {STACKING_BUDGET_S}s)", flush=True)

        t = time.time()
        lgb_p, lgb_cv = tune_lgb(X_sub, y_train, splits, N_TRIALS)
        print(f"[dorothea] LGBM tuned cv-auc={lgb_cv:.4f} in {time.time()-t:.0f}s", flush=True)
        if time.time() - t_attempt > STACKING_BUDGET_S:
            raise TimeoutError("LGBM tuning alone exceeded budget")

        t = time.time()
        xgb_p, xgb_cv = tune_xgb(X_sub, y_train, splits, N_TRIALS)
        print(f"[dorothea] XGB  tuned cv-auc={xgb_cv:.4f} in {time.time()-t:.0f}s", flush=True)
        if time.time() - t_attempt > STACKING_BUDGET_S:
            raise TimeoutError("LGBM+XGB tuning exceeded budget")

        t = time.time()
        rf_p, rf_cv = tune_rf(X_sub, y_train, splits, N_TRIALS)
        print(f"[dorothea] RF   tuned cv-auc={rf_cv:.4f} in {time.time()-t:.0f}s", flush=True)
        if time.time() - t_attempt > STACKING_BUDGET_S:
            raise TimeoutError("Tuning all 3 bases exceeded budget")

        lgb_clf = lgb.LGBMClassifier(**lgb_p, class_weight="balanced",
                                     n_jobs=2, verbose=-1, random_state=SEED)
        xgb_clf = xgb.XGBClassifier(**xgb_p, scale_pos_weight=SCALE_POS_WEIGHT,
                                    tree_method="hist", n_jobs=2,
                                    eval_metric="auc", random_state=SEED, verbosity=0)
        rf_clf = RandomForestClassifier(**rf_p, class_weight="balanced",
                                        n_jobs=2, random_state=SEED)
        stack = StackingClassifier(
            estimators=[("lgb", lgb_clf), ("xgb", xgb_clf), ("rf", rf_clf)],
            final_estimator=LogisticRegression(C=1.0, max_iter=2000,
                                               class_weight="balanced",
                                               random_state=SEED),
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
            n_jobs=1, passthrough=False,
        )
        t = time.time()
        stack.fit(X_sub, y_train)
        print(f"[dorothea] StackingClassifier fitted in {time.time()-t:.0f}s", flush=True)
        final_model = stack
        is_stacking = True
        metadata.update({
            "lgb_cv_auc": lgb_cv, "xgb_cv_auc": xgb_cv, "rf_cv_auc": rf_cv,
            "lgb_params": lgb_p, "xgb_params": xgb_p, "rf_params": rf_p,
        })
        print(f"[dorothea] STACKING success.", flush=True)
    except (TimeoutError, Exception) as e:
        print(f"[dorothea] stacking aborted ({type(e).__name__}: {e}); falling back to single LGB",
              flush=True)
        is_stacking = False
        final_model = None

    if final_model is None:
        # Fallback: single Optuna-tuned LightGBM
        print(f"[dorothea] FALLBACK single LGB ({N_TRIALS_FALLBACK} trials)", flush=True)
        t = time.time()
        lgb_p, lgb_cv = tune_lgb(X_sub, y_train, splits, N_TRIALS_FALLBACK)
        print(f"[dorothea] LGBM (fallback) cv-auc={lgb_cv:.4f} in {time.time()-t:.0f}s",
              flush=True)
        clf = lgb.LGBMClassifier(**lgb_p, class_weight="balanced",
                                 n_jobs=-1, verbose=-1, random_state=SEED)
        clf.fit(X_sub, y_train)
        final_model = clf
        metadata.update({"lgb_cv_auc": lgb_cv, "lgb_params": lgb_p})

    bundle = {
        "model": final_model,
        "k1_indices": k1,
        "n_features": int(k1.shape[0]),
        "n_total": 100000,
        "classes": ["Inactive", "Active"],
        "is_stacking": bool(is_stacking),
        "metadata": metadata,
    }
    out = "demo_dorothea_model.pkl"
    joblib.dump(bundle, out)
    size_mb = round(os.path.getsize(out) / 1e6, 2)
    print(f"[dorothea] saved {out} ({size_mb} MB), is_stacking={is_stacking}", flush=True)

    # Verify on first valid sample
    Xv_sub, yv = load_valid_first_row(k1)
    proba = bundle["model"].predict_proba(Xv_sub[:1])[0, 1]
    print(f"[dorothea] verify: proba on valid row 0 = {proba:.4f} (true={int(yv[0])})",
          flush=True)
    print(f"[dorothea] total time {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
