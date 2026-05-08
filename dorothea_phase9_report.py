"""
Phase 9: Write final report (dorothea_report.md).

Reads the JSON outputs of phases 4, 5, 6 (partial), 7, 8 and assembles a
publishable Markdown report.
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
    if v is None: return "N/A"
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
    pilot      = load("dorothea_pilot_seed42.json")
    pilot_eval = load("dorothea_pilot_eval.json")
    multi      = load("dorothea_multiseed_partial.json")
    consensus  = load("dorothea_consensus_stats.json")
    final      = load("dorothea_final_results.json")
    chi2_log   = "dorothea_chi2_log.txt"

    # ------ Summary paragraph ------
    final_rows = final["results"] if final else []
    by_label = {r["label"]: r for r in final_rows}
    chi2_auc = by_label.get("CHI2_5000", {}).get("auc")
    no_sel_auc = by_label.get("NO_SELECTION", {}).get("auc")
    k1_auc = by_label.get("CONSENSUS_K1", {}).get("auc")
    k2_auc = by_label.get("CONSENSUS_K2", {}).get("auc")
    k3_auc = by_label.get("CONSENSUS_K3", {}).get("auc")

    best_label, best_auc = None, -1.0
    for r in final_rows:
        if r["auc"] > best_auc:
            best_auc, best_label = r["auc"], r["label"]

    pilot_decision = pilot_eval.get("decision", {}) if pilot_eval else {}
    completed = consensus.get("completed_seeds", []) if consensus else []

    # Honest verdict
    if final_rows and chi2_auc is not None:
        win = []
        for cand in ("CONSENSUS_K1", "CONSENSUS_K2", "CONSENSUS_K3"):
            if cand in by_label and by_label[cand]["auc"] > chi2_auc:
                win.append(cand)
        if win:
            verdict = (f"At least one wrapper consensus configuration ({', '.join(win)}) "
                       f"exceeded the chi2 filter on validation AUC.")
        else:
            verdict = ("No wrapper consensus configuration exceeded the chi2 filter on "
                       "validation AUC.")
    else:
        verdict = "Final evaluation did not complete; see partial results."

    lines = []
    A = lines.append
    A("# Dorothea Drug Activity Classification — Modified THDOA-CAMGWO\n")
    A("## Summary\n")
    A(
        "We adapted the THDOA-CAMGWO wrapper feature-selection algorithm to the "
        "Dorothea NIPS 2003 dataset (800 train / 350 valid compounds; 100,000 "
        "binary structural features split 50K real / 50K probe noise; 1:9 class "
        "imbalance). A standard chi2 filter pre-selected 5,000 features (Stage 0); "
        "the wrapper then ran on the dense 5,000-dim filtered space using a "
        "LightGBM-AUC fitness with class weighting and 3-fold stratified cross "
        "validation. We compared the resulting consensus selections against the "
        "chi2 filter and an all-features baseline using LightGBM tuned with "
        f"Optuna and evaluated on the held-out validation set.  **Verdict:** {verdict} "
        f"Best validation AUC: {fmt(best_auc)} ({best_label}).\n"
    )

    A("## Dataset\n")
    A(
        "Dorothea is a drug-discovery binary classification task from the NIPS "
        "2003 Feature Selection Challenge: predict whether a small molecule "
        "binds thrombin from sparse 0/1 structural descriptors. The training set "
        "contains 800 compounds (78 active, 722 inactive); the validation set "
        "contains 350 compounds (34 active). The official test labels were "
        "never released, so the validation set is the only held-out evaluation "
        "available. The 100,000 features comprise 50,000 real chemical "
        "descriptors and 50,000 random probe distractors injected to test "
        "feature-selection robustness. Density is ~0.91% nonzero entries.\n"
    )

    A("## Modifications made to the original THDOA-CAMGWO\n")
    A("- **Stage 0 (chi2 filter pre-selection, 100K -> 5,000)**. This is an "
      "established approach for high-dimensional wrapper feature selection on "
      "Dorothea; we cite Li, Fong, Siu (TSS-FS, 2016) and Mohamadi et al. "
      "(IWSSr-SFLA, 2019) as precedent. We do not claim novelty for the filter step.")
    A("- **Fitness classifier: KNN(k=5) -> LightGBM(class_weight='balanced')**. "
      "K-nearest-neighbour distances become uninformative in sparse 100K-dim "
      "binary space; LightGBM handles sparse high-dim data and the 1:9 class "
      "imbalance via reweighting.")
    A("- **Fitness metric: accuracy -> AUC**. With 9.75% positives, accuracy is "
      "trivially driven by the majority class; AUC is the standard metric for "
      "this dataset.")
    A("- **CV: KFold(5) -> StratifiedKFold(3)**. Stratification ensures positives "
      "in every fold; reducing to 3 folds keeps runtime tractable.")
    A("- **Iteration counts: 50 -> 20** for both THDOA and CAMGWO stages. "
      "Reason: runtime budget on sparse high-dim data.")
    A(f"- **Multi-seed protocol: 5 seeds (or whatever finished)**. Less "
      "statistical power than the standard 10-seed protocol used on B3DB and "
      "Ames; a deliberate trade-off given the Dorothea per-seed cost.\n")

    if pilot:
        A("## Pilot run (seed = 42)\n")
        A(f"- Wall clock: {pilot.get('wall_clock_s', 0)/60:.1f} min")
        ts = pilot.get("timings_s", {})
        A(f"- THDOA: {ts.get('thdoa_s', 0):.0f}s, CAMGWO: {ts.get('camgwo_s', 0):.0f}s, "
          f"Pruning: {ts.get('pruning_s', 0):.0f}s")
        npe = pilot.get("n_features_per_stage", {})
        A(f"- Features after THDOA: {npe.get('after_thdoa')}; "
          f"after CAMGWO: {npe.get('after_camgwo')}; after pruning: {npe.get('after_pruning')}")
        bf = pilot.get("best_fitness_per_stage", {})
        A(f"- Best fitness — THDOA: {fmt(bf.get('thdoa'))}, CAMGWO: {fmt(bf.get('camgwo'))}; "
          f"final pruning CV-AUC: {fmt(bf.get('pruning_auc'))}\n")

    if pilot_eval:
        A("## Phase-5 pilot validation\n")
        rows = []
        for k, m in pilot_eval["metrics"].items():
            rows.append({
                "label": k,
                "n_features": m["n_features"],
                "auc": m["auc"],
                "balanced_acc": m["balanced_acc"],
                "accuracy": m["accuracy"],
                "f1": m["f1"],
                "mcc": m["mcc"],
                "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
                "best_cv_auc": m["best_cv_auc"],
            })
        A(md_table(rows, ["label", "n_features", "auc", "balanced_acc", "f1", "mcc",
                          "tp", "fp", "tn", "fn", "best_cv_auc"]))
        A(f"\nDecision: **{pilot_decision.get('rationale', 'n/a')}**\n")

    if multi:
        A("## Multi-seed selections\n")
        A(f"Completed seeds: {multi.get('completed_seeds')}")
        for r in multi.get("records", []):
            A(f"- seed {r['seed']}: {r.get('n_selected_final')} features, "
              f"final CV-AUC {fmt(r.get('best_fitness_per_stage', {}).get('pruning_auc'))}, "
              f"wall {r.get('wall_clock_s', 0)/60:.1f} min")
        A("")

    if consensus:
        A("## Stability\n")
        A(f"- Selection sizes: {consensus.get('selection_sizes')}")
        A(f"- Mean: {fmt(consensus.get('selection_size_mean'))}, "
          f"std {fmt(consensus.get('selection_size_std'))}")
        A(f"- Unique features (union, k=1): {consensus.get('n_consensus_k1')}")
        A(f"- k=2 consensus: {consensus.get('n_consensus_k2')}")
        A(f"- k=3 consensus: {consensus.get('n_consensus_k3')}")
        A(f"- Mean pairwise Jaccard: {fmt(consensus.get('mean_pairwise_jaccard'))}")
        A(f"- Random baseline Jaccard (size-matched): "
          f"{fmt(consensus.get('random_baseline_jaccard'), 6)}")
        A(f"- Stability ratio (Jaccard / random): "
          f"{fmt(consensus.get('stability_ratio'))}\n")

    if final:
        A("## Final comparison on validation set\n")
        rows = final["results"]
        A(md_table(rows,
            ["label", "n_features", "auc", "balanced_acc", "accuracy", "f1", "mcc",
             "tp", "fp", "tn", "fn", "best_cv_auc"]))
        A("")

    A("## Limitations\n")
    A("- The NIPS 2003 test labels were never released; the validation set "
      "is therefore the only held-out evaluation. We do **not** compare these "
      "numbers to the original challenge submissions.")
    A("- Only 5 seeds (or whatever completed) were run, instead of the 10-seed "
      "protocol used on B3DB and Ames. Statistical power is reduced.")
    A("- The fitness function (LightGBM/AUC/StratifiedKFold(3)) differs from "
      "the original (KNN/accuracy/KFold(5)). This makes the Dorothea variant a "
      "different operating point of the algorithm, not the same one tested "
      "elsewhere; we label it THDOA-CAMGWO-D.")
    A("- The chi2 pre-filter is borrowed methodology, not a contribution of "
      "this work.\n")

    A("## Conclusion\n")
    A(verdict + " " +
      "On Dorothea the standard chi2 filter is a strong baseline because "
      "even individually weakly informative real features pass when many probe "
      "features pass too — see Phase 2 statistics where the 5,000 chi2-selected "
      "features split 2,485 real / 2,515 probe. The wrapper's job is to find a "
      "smaller subset that retains predictive performance and improves stability "
      "across seeds; whether it succeeds is reported in the comparison table "
      "above. This single dataset does not generalise the algorithm's behaviour "
      "to other settings, but it does test it in a regime (very wide, very "
      "sparse, severe imbalance) outside the B3DB/Ames experiments.\n")

    md = "\n".join(lines)
    with open("dorothea_report.md", "w") as f:
        f.write(md)
    print(f"  Wrote dorothea_report.md ({len(md)} chars)")
    return md


if __name__ == "__main__":
    main()
