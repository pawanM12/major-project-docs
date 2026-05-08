"""
Phase 1: Load and verify Dorothea sparse dataset.
"""
import numpy as np
import scipy.sparse as sp
import time, os, sys

DATA_DIR = "dorothea_data"
N_FEATURES = 100000


def parse_sparse_file(path, n_samples, n_features):
    print(f"  Parsing {path} ...")
    M = sp.lil_matrix((n_samples, n_features), dtype=np.uint8)
    n_empty = 0
    n_nz = 0
    with open(path, 'r') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                n_empty += 1
                continue
            try:
                idxs = np.fromstring(line, sep=' ', dtype=np.int64)
            except Exception as e:
                print(f"  ERROR parsing line {i+1}: {e}")
                raise
            # 1-indexed -> 0-indexed
            idxs0 = idxs - 1
            if (idxs0 < 0).any() or (idxs0 >= n_features).any():
                bad = idxs[(idxs0 < 0) | (idxs0 >= n_features)]
                raise ValueError(f"Out-of-range feature indices on line {i+1}: {bad[:10]}")
            M[i, idxs0] = 1
            n_nz += len(idxs0)
    return M.tocsr(), n_empty, n_nz


def load_labels(path):
    y = np.loadtxt(path, dtype=np.int64)
    # -1/+1 -> 0/1
    y_bin = ((y + 1) // 2).astype(np.int64)
    if not set(np.unique(y_bin).tolist()).issubset({0, 1}):
        raise ValueError(f"Labels not in 0/1 after conversion: {np.unique(y_bin)}")
    return y_bin


def main():
    t0 = time.time()
    print(f"[Phase 1] Loading Dorothea (started {time.strftime('%H:%M:%S')})")

    # Labels
    y_train = load_labels(os.path.join(DATA_DIR, "dorothea_train.labels"))
    y_valid = load_labels(os.path.join(DATA_DIR, "dorothea_valid.labels"))
    print(f"  y_train: shape={y_train.shape}, positives={int(y_train.sum())}, classes={np.unique(y_train).tolist()}")
    print(f"  y_valid: shape={y_valid.shape}, positives={int(y_valid.sum())}, classes={np.unique(y_valid).tolist()}")

    # Train data
    X_train, ne_tr, nz_tr = parse_sparse_file(
        os.path.join(DATA_DIR, "dorothea_train.data"),
        n_samples=y_train.shape[0], n_features=N_FEATURES)

    # Valid data
    X_valid, ne_va, nz_va = parse_sparse_file(
        os.path.join(DATA_DIR, "dorothea_valid.data"),
        n_samples=y_valid.shape[0], n_features=N_FEATURES)

    # Verification
    print("\n[VERIFICATION]")
    print(f"  X_train shape: {X_train.shape}  (expect (800, 100000))")
    print(f"  X_valid shape: {X_valid.shape}  (expect (350, 100000))")
    print(f"  Train positives: {int(y_train.sum())}  (expect 78)")
    print(f"  Valid positives: {int(y_valid.sum())}  (expect 34)")

    tr_density = X_train.nnz / (X_train.shape[0] * X_train.shape[1])
    va_density = X_valid.nnz / (X_valid.shape[0] * X_valid.shape[1])
    print(f"  X_train density: {tr_density*100:.4f}%  ({X_train.nnz} nonzeros)")
    print(f"  X_valid density: {va_density*100:.4f}%  ({X_valid.nnz} nonzeros)")
    tr_mb = (X_train.data.nbytes + X_train.indices.nbytes + X_train.indptr.nbytes) / 1e6
    va_mb = (X_valid.data.nbytes + X_valid.indices.nbytes + X_valid.indptr.nbytes) / 1e6
    print(f"  X_train memory (sparse): {tr_mb:.2f} MB")
    print(f"  X_valid memory (sparse): {va_mb:.2f} MB")
    print(f"  Train empty rows: {ne_tr}  Valid empty rows: {ne_va}")

    # Active features (nonzero in at least one training sample)
    col_nz = np.asarray((X_train != 0).sum(axis=0)).ravel()
    n_active = int((col_nz > 0).sum())
    print(f"  Active train features (>=1 nonzero): {n_active} / {N_FEATURES}")

    # Real:probe split
    n_real_active   = int((col_nz[:50000] > 0).sum())
    n_probe_active  = int((col_nz[50000:] > 0).sum())
    print(f"  Real active: {n_real_active} / 50000")
    print(f"  Probe active: {n_probe_active} / 50000")

    # Stop conditions
    errors = []
    if X_train.shape != (800, 100000): errors.append(f"X_train shape wrong: {X_train.shape}")
    if X_valid.shape != (350, 100000): errors.append(f"X_valid shape wrong: {X_valid.shape}")
    if y_train.sum() != 78: errors.append(f"Train positives = {y_train.sum()}, expected 78")
    if y_valid.sum() != 34: errors.append(f"Valid positives = {y_valid.sum()}, expected 34")
    if errors:
        print("\nSTOP — verification failures:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    # Save
    out_path = "dorothea_data_loaded.npz"
    np.savez(out_path,
             X_train_data=X_train.data, X_train_indices=X_train.indices, X_train_indptr=X_train.indptr,
             X_valid_data=X_valid.data, X_valid_indices=X_valid.indices, X_valid_indptr=X_valid.indptr,
             X_train_shape=np.array(X_train.shape), X_valid_shape=np.array(X_valid.shape),
             y_train=y_train, y_valid=y_valid)
    print(f"\n  Saved to {out_path}  ({os.path.getsize(out_path)/1e6:.2f} MB)")
    print(f"[Phase 1] Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
