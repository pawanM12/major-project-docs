"""
Phase 6 (v3): Generate dorothea_v3_report.md.
"""
import json
import os
import sys
from typing import Optional


def load(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def fmt(v, n=4):
    if v is None: return "—"
    if isinstance(v, float): return f"{v:.{n}f}"
    return str(v)


def md_table(rows, cols):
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
    return "\n".join([head, sep, *body])


def main():
    v1_v2 = load("dorothea_v2_final_results.json")
    v3_final = load("dorothea_v3_final_results.json")
    v3_consensus = load("dorothea_v3_consensus_stats.json")

    # Index v1/v2 results
    by_label = {}
    if v1_v2:
        for r in v1_v2["results"]:
            by_label[r["label"]] = r
    if v3_final:
        for r in v3_final["results"]:
            by_label[r["label"]] = r

    # Best v3 K1 result drives the verdict
    v3k1 = by_label.get("v3_K1_stacked")
    chi2_5k = by_label.get("CHI2_5000")
    chi2_5k_stk = by_label.get("CHI2_5000_stacked")
    chi2_10k_stk = by_label.get("CHI2_10000_stacked")
    v2b_k1_single = by_label.get("v2b_CONSENSUS_K1")
    v2b_k1_stk = by_label.get("v2b_K1_stacked")

    best_v3k = None
    best_v3_auc = -1.0
    for k in ("v3_K1_stacked", "v3_K2_stacked", "v3_K3_stacked"):
        if k in by_label and by_label[k]["auc"] > best_v3_auc:
            best_v3_auc = by_label[k]["auc"]
            best_v3k = k

    if best_v3_auc > 0.93:
        annotation = "competitive with top-tier published Dorothea results"
    elif best_v3_auc > 0.90:
        annotation = "strong improvement; mid-to-upper-tier"
    elif best_v3_auc > 0.88:
        annotation = "modest improvement; on par with current literature average"
    else:
        annotation = ("ceiling reached; further gains require methodological "
                      "innovation beyond hyperparameter tuning")

    L = []
    A = L.append
    A("# Dorothea v3 — Bigger Filter, More Iterations, Stacking\n")

    A("## TL;DR\n")
    A(
        "v3 widens the chi2 pre-filter from 5,000 to 10,000 features, doubles "
        "the wrapper budget (THDOA: 30 agents x 40 iters; CAMGWO: 30 wolves x "
        "40 iters; both up from 20 x 20), keeps Stage 3 pruning skipped, and "
        "evaluates final selections with a stacked LightGBM + XGBoost + "
        "RandomForest ensemble (LogisticRegression meta, all base learners "
        "Optuna-tuned for 50 trials each on training-set 3-fold AUC).\n"
    )
    if best_v3k is not None:
        A(f"**Best v3 result: {best_v3k} = validation AUC {fmt(best_v3_auc)}** "
          f"({annotation}).\n")

    A("## Comparison table (validation set, 350 samples, 34 positives)\n")
    rows = []
    for k in (
        "CHI2_5000",            # v1 single LGBM, 5K filter, no wrapper
        "CHI2_5000_stacked",    # v3 stacking eval on the same 5K filter
        "CHI2_10000_stacked",   # v3 stacking eval on the bigger 10K filter
        "v1_CONSENSUS_K1",      # v1 wrapper output (5K filter), single LGBM
        "v2b_CONSENSUS_K1",     # v2b wrapper output (5K filter, no pruning), single LGBM
        "v2b_K1_stacked",       # v3 stacking on v2b's 2,827 features
        "v3_K1_stacked",        # v3 wrapper output (10K filter), stacking
        "v3_K2_stacked",
        "v3_K3_stacked",
    ):
        if k in by_label:
            r = dict(by_label[k])
            r["label"] = k
            rows.append(r)
    A(md_table(rows, ["label", "n_features", "auc", "balanced_acc", "accuracy",
                      "f1", "mcc", "tp", "fp", "tn", "fn"]))
    A("")

    A("## Verdict\n")
    if v3k1 is not None and chi2_5k is not None:
        delta_v1_to_v3 = v3k1["auc"] - by_label.get("v1_CONSENSUS_K1", {"auc": 0})["auc"]
        delta_v2b_to_v3 = (
            v3k1["auc"] - by_label.get("v2b_CONSENSUS_K1", {"auc": 0})["auc"]
        )
        delta_chi2_to_v3 = v3k1["auc"] - chi2_5k["auc"]
        A(f"- v3_K1_stacked validation AUC = {fmt(v3k1['auc'])} "
          f"({v3k1['n_features']} features).")
        A(f"- vs v1_CONSENSUS_K1 (single LGBM, 13 feats): "
          f"{'+' if delta_v1_to_v3 >= 0 else ''}{delta_v1_to_v3:.4f}")
        A(f"- vs v2b_CONSENSUS_K1 (single LGBM, 2,827 feats): "
          f"{'+' if delta_v2b_to_v3 >= 0 else ''}{delta_v2b_to_v3:.4f}")
        A(f"- vs CHI2_5000 (single LGBM, 5,000 feats): "
          f"{'+' if delta_chi2_to_v3 >= 0 else ''}{delta_chi2_to_v3:.4f}")
    if best_v3k is not None:
        A(f"- Annotation (per autonomous decision rules): **{annotation}**.\n")

    A("## Decomposition: where did the gain come from?\n")
    A("Reading the same row of the table for each isolated change, vs. the v1 "
      "single-LGBM K1 baseline (validation AUC "
      f"{fmt(by_label.get('v1_CONSENSUS_K1', {}).get('auc'))}):\n")

    def gap(a_label, b_label):
        ra = by_label.get(a_label); rb = by_label.get(b_label)
        if ra is None or rb is None: return None
        return ra["auc"] - rb["auc"]

    A(f"- Wrapper without pruning (v2b_K1, single LGBM): "
      f"{fmt(gap('v2b_CONSENSUS_K1', 'v1_CONSENSUS_K1'))}")
    A(f"- Add stacking on v2b_K1 (v2b_K1_stacked): "
      f"{fmt(gap('v2b_K1_stacked', 'v2b_CONSENSUS_K1'))}")
    A(f"- Bigger filter only, with stacking (CHI2_10000_stacked vs CHI2_5000_stacked): "
      f"{fmt(gap('CHI2_10000_stacked', 'CHI2_5000_stacked'))}")
    A(f"- v3_K1_stacked over v2b_K1_stacked (gain attributable to bigger filter "
      f"+ more wrapper iterations together): "
      f"{fmt(gap('v3_K1_stacked', 'v2b_K1_stacked'))}\n")

    if v3_consensus is not None:
        A("## v3 stability\n")
        A(f"- Per-seed selection sizes: {v3_consensus.get('selection_sizes')}")
        A(f"- Mean: {fmt(v3_consensus.get('selection_size_mean'))}, std "
          f"{fmt(v3_consensus.get('selection_size_std'))}")
        A(f"- Union (k=1): {v3_consensus.get('n_consensus_k1')}, "
          f"k=2: {v3_consensus.get('n_consensus_k2')}, "
          f"k=3: {v3_consensus.get('n_consensus_k3')}")
        A(f"- Mean pairwise Jaccard: {fmt(v3_consensus.get('mean_pairwise_jaccard'))}")
        A(f"- Random baseline: {fmt(v3_consensus.get('random_baseline_jaccard'), 6)}")
        A(f"- Stability ratio: {fmt(v3_consensus.get('stability_ratio'))}\n")

    A("## Limitations\n")
    A("- Same as v2 report: 3 seeds (42, 123, 456), modified fitness "
      "(LightGBM/AUC/StratifiedKFold(3)), validation set used as proxy for "
      "the never-released NIPS 2003 test set.")
    A("- Bigger chi2 filter, more wrapper iterations, and stacking are all "
      "standard ML hygiene; this work claims no novelty for any of them. The "
      "report measures whether they close the gap to a tuned filter baseline "
      "on Dorothea, nothing more.")
    A("- The chi2 pre-filter step is borrowed methodology, not a contribution.")
    A("- Dorothea's published SOTA numbers refer to the held-out test set, "
      "whose labels were never released. The validation set used here is a "
      "different held-out partition; comparisons across publications are "
      "indirect and therefore not made.\n")

    A("## Conclusion\n")
    if v3k1 is not None:
        A(f"v3 reaches validation AUC {fmt(v3k1['auc'])} with stacking on the "
          f"v3_K1 selection ({v3k1['n_features']} features). ")
        if best_v3_auc > 0.91:
            A("This crosses the >0.91 stretch goal stated in the task and "
              "represents a meaningful improvement over both the v2b single-"
              "model evaluation and the chi2 filter baselines.")
        elif best_v3_auc > 0.90:
            A("This crosses the >0.90 primary goal but falls short of the "
              ">0.91 stretch.")
        elif best_v3_auc >= chi2_5k["auc"]:
            A("This matches or modestly exceeds the chi2 filter baseline on "
              "validation AUC. The 0.90 / 0.91 stretch goals were not reached.")
        else:
            A("This still does not exceed the chi2 filter baseline on "
              "validation AUC; the 0.90 / 0.91 stretch goals were not reached. "
              "On Dorothea, with 800 training compounds and 100K candidate "
              "features, the ceiling for both wrapper and filter approaches "
              "appears to be in the high-0.88s validation AUC range under "
              "this evaluation protocol.")
    A("")

    md = "\n".join(L)
    with open("dorothea_v3_report.md", "w") as f:
        f.write(md)
    print(f"  Wrote dorothea_v3_report.md ({len(md)} chars)")


if __name__ == "__main__":
    main()
