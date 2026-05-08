"""
Phase 2: Prepare 8-10 sample compounds per dataset for the Streamlit demo.

Outputs:
    demo_b3db_samples.csv          (10 rows, original cols + compound_id; active -> true_label)
    demo_ames_samples.csv          (10 rows, same)
    demo_dorothea_samples_X.npy    (8 x 6393 float32)
    demo_dorothea_samples_meta.csv (compound_id, true_label)
"""
import sys
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp


def sample_smiles_dataset(name: str, in_path: str, prefix: str, out_csv: str):
    print(f"\n[{name}] loading {in_path} ...", flush=True)
    df = pd.read_csv(in_path)
    if "active" not in df.columns or "smiles" not in df.columns:
        print(f"[{name}] STOP: required columns missing", flush=True)
        sys.exit(1)

    np.random.seed(42)
    pos_idx = df.index[df["active"] == 1].tolist()
    neg_idx = df.index[df["active"] == 0].tolist()
    if len(pos_idx) < 5 or len(neg_idx) < 5:
        print(f"[{name}] STOP: not enough rows per class (pos={len(pos_idx)}, neg={len(neg_idx)})",
              flush=True)
        sys.exit(1)
    sel_pos = np.random.choice(pos_idx, 5, replace=False)
    sel_neg = np.random.choice(neg_idx, 5, replace=False)
    sel = np.concatenate([sel_pos, sel_neg])
    np.random.shuffle(sel)

    sub = df.loc[sel].reset_index(drop=True).copy()
    sub.insert(0, "compound_id", [f"{prefix}_{i+1:03d}" for i in range(len(sub))])
    sub = sub.rename(columns={"active": "true_label"})

    # Verify column order is preserved against the trained bundle
    bundle_path = f"demo_{name}_model.pkl"
    bundle = joblib.load(bundle_path)
    feat_cols = bundle["feature_columns"]
    missing = [c for c in feat_cols if c not in sub.columns]
    if missing:
        print(f"[{name}] STOP: {len(missing)} feature columns missing in samples (e.g. {missing[:3]})",
              flush=True)
        sys.exit(1)

    sub.to_csv(out_csv, index=False)
    print(f"[{name}] saved {out_csv} shape={sub.shape}", flush=True)
    print(f"[{name}] true_label counts: {sub['true_label'].value_counts().to_dict()}", flush=True)

    # Verify model proba on first row
    X1 = sub.iloc[0][feat_cols].values.reshape(1, -1).astype(float)
    p = bundle["model"].predict_proba(X1)[0, 1]
    print(f"[{name}] verify proba on first sample = {p:.4f}  (true_label={int(sub.iloc[0]['true_label'])})",
          flush=True)
    if not (0.0 <= p <= 1.0):
        print(f"[{name}] STOP: proba out of [0,1]", flush=True)
        sys.exit(1)


def sample_dorothea():
    print(f"\n[dorothea] loading data + model bundle ...", flush=True)
    z = np.load("dorothea_data_loaded.npz")
    Xv = sp.csr_matrix(
        (z["X_valid_data"], z["X_valid_indices"], z["X_valid_indptr"]),
        shape=tuple(z["X_valid_shape"]),
    )
    yv = z["y_valid"]
    print(f"[dorothea] X_valid {Xv.shape}, y_valid pos={int(yv.sum())}/{len(yv)}", flush=True)

    bundle = joblib.load("demo_dorothea_model.pkl")
    k1 = bundle["k1_indices"]
    print(f"[dorothea] k1 indices: {k1.shape}", flush=True)

    np.random.seed(42)
    pos_idx = np.where(yv == 1)[0]
    neg_idx = np.where(yv == 0)[0]
    print(f"[dorothea] valid pos {len(pos_idx)}  neg {len(neg_idx)}", flush=True)
    if len(pos_idx) < 4 or len(neg_idx) < 4:
        print(f"[dorothea] STOP: not enough validation rows per class", flush=True)
        sys.exit(1)
    sel_pos = np.random.choice(pos_idx, 4, replace=False)
    sel_neg = np.random.choice(neg_idx, 4, replace=False)
    sel = np.concatenate([sel_pos, sel_neg])
    np.random.shuffle(sel)

    X_samples = Xv[sel][:, k1].toarray().astype(np.float32)
    print(f"[dorothea] X_samples {X_samples.shape}", flush=True)
    np.save("demo_dorothea_samples_X.npy", X_samples)

    meta = pd.DataFrame({
        "compound_id": [f"DRT_{i+1:03d}" for i in range(len(sel))],
        "true_label": yv[sel].astype(int),
    })
    meta.to_csv("demo_dorothea_samples_meta.csv", index=False)
    print(f"[dorothea] saved demo_dorothea_samples_X.npy + demo_dorothea_samples_meta.csv",
          flush=True)
    print(f"[dorothea] true_label counts: {meta['true_label'].value_counts().to_dict()}",
          flush=True)

    p = bundle["model"].predict_proba(X_samples[:1])[0, 1]
    print(f"[dorothea] verify proba on first sample = {p:.4f}  (true_label={int(meta.iloc[0]['true_label'])})",
          flush=True)
    if not (0.0 <= p <= 1.0):
        print(f"[dorothea] STOP: proba out of [0,1]", flush=True)
        sys.exit(1)


def main():
    sample_smiles_dataset("b3db", "b3db_preprocessed.csv", "B3DB", "demo_b3db_samples.csv")
    sample_smiles_dataset("ames", "ames_preprocessed.csv", "AMES", "demo_ames_samples.csv")
    sample_dorothea()


if __name__ == "__main__":
    main()
