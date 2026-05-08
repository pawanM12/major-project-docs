"""
v2 consensus aggregation across the 3 seeds for one tag (v2a or v2b).

Usage:
    python3 dorothea_v2_consensus.py {v2a|v2b}
"""
import json
import os
import sys
from itertools import combinations

import numpy as np


SEEDS = [42, 123, 456]
N_FILTERED = 5000


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("v2a", "v2b"):
        print("usage: dorothea_v2_consensus.py {v2a|v2b}")
        sys.exit(1)
    tag = sys.argv[1]

    sels = {}
    for s in SEEDS:
        p = f"dorothea_{tag}_seed_{s}_features.npy"
        if not os.path.exists(p):
            print(f"MISSING {p}")
            sys.exit(1)
        sels[s] = set(np.load(p).tolist())
        print(f"  {tag} seed {s}: {len(sels[s])} features")

    vote = {}
    for ss in sels.values():
        for f_ in ss:
            vote[f_] = vote.get(f_, 0) + 1

    union = sorted(vote.keys())
    k2 = sorted([f for f, v in vote.items() if v >= 2])
    k3 = sorted([f for f, v in vote.items() if v >= 3])

    np.save(f"dorothea_{tag}_consensus_k1.npy", np.asarray(union, dtype=np.int64))
    np.save(f"dorothea_{tag}_consensus_k2.npy", np.asarray(k2,    dtype=np.int64))
    np.save(f"dorothea_{tag}_consensus_k3.npy", np.asarray(k3,    dtype=np.int64))

    seed_list = list(sels.keys())
    pairs = list(combinations(seed_list, 2))
    jaccards = []
    for a, b in pairs:
        A, B = sels[a], sels[b]
        u = len(A | B)
        i = len(A & B)
        jaccards.append(i / u if u > 0 else 0.0)
    mean_j = float(np.mean(jaccards)) if jaccards else None

    sizes = [len(s) for s in sels.values()]
    avg_size = float(np.mean(sizes))
    rand_j = avg_size / (2 * N_FILTERED - avg_size) if avg_size > 0 else 0.0
    stability = mean_j / rand_j if (rand_j > 0 and mean_j is not None) else None

    stats = {
        "tag": tag,
        "completed_seeds":         seed_list,
        "n_seeds":                 len(seed_list),
        "selection_sizes":         {str(s): len(v) for s, v in sels.items()},
        "selection_size_mean":     avg_size,
        "selection_size_std":      float(np.std(sizes)),
        "n_unique_union":          len(union),
        "n_consensus_k1":          len(union),
        "n_consensus_k2":          len(k2),
        "n_consensus_k3":          len(k3),
        "pairwise_jaccards":       jaccards,
        "mean_pairwise_jaccard":   mean_j,
        "random_baseline_jaccard": rand_j,
        "stability_ratio":         stability,
        "n_filtered_space":        N_FILTERED,
    }
    with open(f"dorothea_{tag}_consensus_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"  Union (k=1):     {len(union)}")
    print(f"  k=2 consensus:   {len(k2)}")
    print(f"  k=3 consensus:   {len(k3)}")
    print(f"  Mean pairwise J: {mean_j}")
    print(f"  Random baseline: {rand_j:.6f}")
    print(f"  Stability ratio: {stability}")


if __name__ == "__main__":
    main()
