"""
Phase 1A: Train LightGBM bundles for B3DB and Ames on full preprocessed data.

Saves:
    demo_b3db_model.pkl
    demo_ames_model.pkl
"""
import sys
import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb


CONFIGS = {
    "b3db": {"path": "b3db_preprocessed.csv", "expected_n_features": 1328},
    "ames": {"path": "ames_preprocessed.csv", "expected_n_features": 1280},
}


def main():
    for name, cfg in CONFIGS.items():
        t0 = time.time()
        print(f"\n[{name}] loading {cfg['path']} ...", flush=True)
        df = pd.read_csv(cfg["path"])
        print(f"[{name}] shape={df.shape}", flush=True)

        feature_columns = [c for c in df.columns if c not in ("active", "smiles")]
        n_feat = len(feature_columns)
        print(f"[{name}] feature_columns: {n_feat} (expected {cfg['expected_n_features']})",
              flush=True)
        if n_feat != cfg["expected_n_features"]:
            print(f"[{name}] STOP: feature count mismatch", flush=True)
            sys.exit(1)

        X = df[feature_columns].values
        y = df["active"].values.astype(int)
        print(f"[{name}] X={X.shape}, y={y.shape}, pos={int(y.sum())}/{len(y)}", flush=True)

        clf = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=63,
            class_weight="balanced", random_state=42, verbose=-1, n_jobs=-1,
        )
        clf.fit(X, y)
        print(f"[{name}] trained in {time.time() - t0:.1f}s", flush=True)

        bundle = {
            "model": clf,
            "feature_columns": feature_columns,
            "n_features": n_feat,
            "classes": ["Inactive", "Active"],
        }
        out = f"demo_{name}_model.pkl"
        joblib.dump(bundle, out)
        size_mb = round(__import__("os").path.getsize(out) / 1e6, 2)
        print(f"[{name}] saved {out} ({size_mb} MB)", flush=True)

        # Verify
        b = joblib.load(out)
        proba = b["model"].predict_proba(X[:1, :])[0, 1]
        print(f"[{name}] verify: proba on row 0 = {proba:.4f} (true={int(y[0])})", flush=True)
        if not (0.0 <= proba <= 1.0):
            print(f"[{name}] STOP: proba out of range", flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
