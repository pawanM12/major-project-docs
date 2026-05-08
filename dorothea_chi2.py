"""
Phase 2: Chi2 filter pre-selection. 100K -> 5000 features.

Note: 11881 of 100000 features are all-zero in the training set; chi2 returns NaN
for these. We mask them to -inf before ranking.
"""
import numpy as np
import scipy.sparse as sp
import time, os, sys

from sklearn.feature_selection import chi2


def load_train():
    z = np.load("dorothea_data_loaded.npz")
    X_train = sp.csr_matrix(
        (z['X_train_data'], z['X_train_indices'], z['X_train_indptr']),
        shape=tuple(z['X_train_shape']))
    y_train = z['y_train']
    return X_train, y_train


def main():
    t0 = time.time()
    print(f"[Phase 2] Chi2 filter (started {time.strftime('%H:%M:%S')})")
    X_train, y_train = load_train()
    print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")

    scores, _ = chi2(X_train, y_train)
    n_nan = int(np.isnan(scores).sum())
    print(f"  Chi2: NaN scores={n_nan} (all-zero columns), finite={(np.isfinite(scores) & (scores>0)).sum()}")

    # Replace NaN with -inf so they sort last
    safe_scores = np.where(np.isnan(scores), -np.inf, scores)

    # Top-k by safe score
    k = 5000
    selected_idx = np.sort(np.argsort(-safe_scores)[:k])
    if len(selected_idx) != k:
        print(f"STOP — got {len(selected_idx)}, expected {k}")
        sys.exit(1)

    # Sanity: make sure no NaN/inactive snuck in
    if np.isnan(scores[selected_idx]).any():
        print("STOP — NaN-scored feature still in selection")
        sys.exit(1)

    print(f"  Features retained: {len(selected_idx)}")

    # Real:probe ratio (real = 0..49999, probe = 50000..99999)
    n_real = int((selected_idx < 50000).sum())
    n_probe = int((selected_idx >= 50000).sum())
    ratio = n_real / max(n_probe, 1)
    print(f"  Real:probe in selected = {n_real}:{n_probe}  (ratio {ratio:.3f})")
    if abs(n_real - n_probe) < 250:
        print("  WARN: real:probe close to 50/50 — chi2 signal may be weak on this data.")

    # Top 20 chi2 scores
    top20 = np.argsort(-safe_scores)[:20]
    print(f"  Top 20 chi2 scores:")
    for rank, idx in enumerate(top20, 1):
        kind = "real" if idx < 50000 else "probe"
        print(f"    {rank:2d}. feat {idx:6d} ({kind}): score={scores[idx]:.4f}")

    # Score distribution in selected
    sel_scores = scores[selected_idx]
    print(f"  Selected score stats: min={sel_scores.min():.4f}  median={np.median(sel_scores):.4f}  max={sel_scores.max():.4f}")

    np.save("dorothea_filter_indices.npy", selected_idx)
    print(f"\n  Saved dorothea_filter_indices.npy")
    print(f"[Phase 2] Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
