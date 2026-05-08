"""
Phase 1 (v3): Larger chi2 filter, k=10000.

NaN-scored (all-zero) columns are masked to -inf so they sort last.
"""
import time
import sys
import numpy as np
import scipy.sparse as sp
from sklearn.feature_selection import chi2


def main():
    t0 = time.time()
    print(f"[Phase 1 v3] chi2 k=10000  start={time.strftime('%H:%M:%S')}")
    z = np.load("dorothea_data_loaded.npz")
    X = sp.csr_matrix(
        (z["X_train_data"], z["X_train_indices"], z["X_train_indptr"]),
        shape=tuple(z["X_train_shape"]),
    )
    y = z["y_train"]
    print(f"  X_train={X.shape}  y_train pos={int(y.sum())}/{len(y)}")

    scores, _ = chi2(X, y)
    n_nan = int(np.isnan(scores).sum())
    n_finite_pos = int((np.isfinite(scores) & (scores > 0)).sum())
    print(f"  chi2: NaN scores={n_nan} (all-zero columns), finite>0={n_finite_pos}")

    safe = np.where(np.isnan(scores), -np.inf, scores)
    k = 10000
    selected = np.sort(np.argsort(-safe)[:k])
    if len(selected) != k:
        print(f"STOP: got {len(selected)} expected {k}")
        sys.exit(1)
    if np.isnan(scores[selected]).any():
        print("STOP: NaN-scored feature in selection")
        sys.exit(1)

    n_real = int((selected < 50000).sum())
    n_probe = int((selected >= 50000).sum())
    print(f"  Real:probe in selected = {n_real}:{n_probe}  (ratio {n_real/max(n_probe,1):.3f})")

    # Top 20 chi2 scores
    top20 = np.argsort(-safe)[:20]
    print(f"  Top 20 chi2 scores:")
    for rank, idx in enumerate(top20, 1):
        kind = "real" if idx < 50000 else "probe"
        print(f"    {rank:2d}. feat {idx:6d} ({kind}): {scores[idx]:.4f}")

    sel_scores = scores[selected]
    print(f"  Selected score: min={sel_scores.min():.4f} median={np.median(sel_scores):.4f} max={sel_scores.max():.4f}")

    # Total active features check
    col_nz = np.asarray((X != 0).sum(axis=0)).ravel()
    print(f"  Total active features (>=1 nz): {int((col_nz>0).sum())} / {X.shape[1]}")

    np.save("dorothea_filter_indices_10k.npy", selected)
    print(f"  Saved dorothea_filter_indices_10k.npy")
    print(f"[Phase 1 v3] Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
