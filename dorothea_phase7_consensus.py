"""
Phase 7: Consensus aggregation across completed seeds.

Reads dorothea_seed_<S>_features.npy for every seed in dorothea_multiseed_partial.json
and produces:
  - dorothea_consensus_k1.npy : union of all selections
  - dorothea_consensus_k2.npy : selected in >=2 seeds
  - dorothea_consensus_k3.npy : selected in >=3 seeds (if applicable)
  - dorothea_consensus_stats.json : sizes, Jaccard stats, stability ratio

Random-baseline Jaccard for two equal-size selections of size k from n:
    k / (2n - k).
"""
import json
import os
import sys
import numpy as np
from itertools import combinations


N_FILTERED = 5000  # filter space, used as the universe for Jaccard baseline


def main():
    if not os.path.exists("dorothea_multiseed_partial.json"):
        print("STOP: dorothea_multiseed_partial.json not found")
        sys.exit(1)
    with open("dorothea_multiseed_partial.json", "r") as f:
        ms = json.load(f)
    seeds = ms["completed_seeds"]
    print(f"  Completed seeds: {seeds}")

    # Load each seed's selected indices in original 100K space
    sels = {}
    for s in seeds:
        path = f"dorothea_seed_{s}_features.npy"
        if not os.path.exists(path):
            print(f"  WARN: {path} missing — skipping seed {s}")
            continue
        sels[s] = set(np.load(path).tolist())
        print(f"  seed {s}: {len(sels[s])} features")

    if not sels:
        print("STOP: no seed selections to aggregate")
        sys.exit(1)

    # Vote count per feature
    vote = {}
    for s_set in sels.values():
        for f_ in s_set:
            vote[f_] = vote.get(f_, 0) + 1

    union_feats   = sorted(vote.keys())
    k2_feats      = sorted([f for f, v in vote.items() if v >= 2])
    k3_feats      = sorted([f for f, v in vote.items() if v >= 3])

    np.save("dorothea_consensus_k1.npy", np.asarray(union_feats, dtype=np.int64))
    np.save("dorothea_consensus_k2.npy", np.asarray(k2_feats,    dtype=np.int64))
    if len(seeds) >= 3:
        np.save("dorothea_consensus_k3.npy", np.asarray(k3_feats, dtype=np.int64))

    # Pairwise Jaccard
    seed_list = list(sels.keys())
    pairs = list(combinations(seed_list, 2))
    jaccards = []
    for a, b in pairs:
        A, B = sels[a], sels[b]
        u = len(A | B)
        i = len(A & B)
        j = i / u if u > 0 else 0.0
        jaccards.append(j)
    mean_j = float(np.mean(jaccards)) if jaccards else None

    # Random baseline Jaccard
    sizes = [len(s) for s in sels.values()]
    avg_size = float(np.mean(sizes))
    rand_j = avg_size / (2 * N_FILTERED - avg_size) if avg_size > 0 else 0.0
    stability = mean_j / rand_j if (rand_j > 0 and mean_j is not None) else None

    stats = {
        "completed_seeds":         seeds,
        "n_seeds":                 len(seeds),
        "selection_sizes":         {str(s): len(v) for s, v in sels.items()},
        "selection_size_mean":     avg_size,
        "selection_size_std":      float(np.std(sizes)),
        "n_unique_union":          len(union_feats),
        "n_consensus_k1":          len(union_feats),
        "n_consensus_k2":          len(k2_feats),
        "n_consensus_k3":          len(k3_feats),
        "pairwise_jaccards":       jaccards,
        "mean_pairwise_jaccard":   mean_j,
        "random_baseline_jaccard": rand_j,
        "stability_ratio":         stability,
        "n_filtered_space":        N_FILTERED,
    }
    with open("dorothea_consensus_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n  Unique features (union):     {len(union_feats)}")
    print(f"  Selected in >=2 seeds (k=2): {len(k2_feats)}")
    print(f"  Selected in >=3 seeds (k=3): {len(k3_feats)}")
    print(f"  Mean pairwise Jaccard:        {mean_j}")
    print(f"  Random baseline Jaccard:      {rand_j:.6f}")
    print(f"  Stability ratio:              {stability}")
    print(f"  Saved dorothea_consensus_stats.json + k* files")


if __name__ == "__main__":
    main()
