from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, spearmanr

from config import OUTPUT_DIR


PHASE1_CASES = OUTPUT_DIR / "explanation_case_metrics.csv"
STABILITY_PER_CASE = OUTPUT_DIR / "stability_per_case_summary.csv"

FIGURE_DIR = OUTPUT_DIR / "figures"


PHASE1_METRICS = [
    "prediction_confidence",
    "shap_top5_share",
    "shap_normalized_entropy",
    "predicted_class_support_share",
    "weighted_context_agreement",
    "top5_weighted_context_agreement",
    "context_contradiction_share",
]

STABILITY_METRICS = [
    "prediction_same_as_reference_mean",
    "probability_abs_change_mean",
    "topk_jaccard_mean",
    "secondary_topk_jaccard_mean",
    "spearman_abs_shap_rank_mean",
    "shap_cosine_similarity_mean",
    "weighted_sign_agreement_mean",
]


def rank_biserial_from_u(u: float, n1: int, n2: int) -> float:
    return float(2.0 * u / (n1 * n2) - 1.0)


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]

    adjusted = np.empty(n, dtype=float)
    running = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        value = ranked[i] * n / rank
        running = min(running, value)
        adjusted[order[i]] = min(running, 1.0)

    return adjusted


def mann_whitney_table(df, group_col, group_a, group_b, metrics, label):
    rows = []
    for metric in metrics:
        a = df.loc[df[group_col].eq(group_a), metric].dropna().to_numpy()
        b = df.loc[df[group_col].eq(group_b), metric].dropna().to_numpy()

        u, p = mannwhitneyu(a, b, alternative="two-sided")
        effect = rank_biserial_from_u(u, len(a), len(b))

        rows.append(
            {
                "comparison_family": label,
                "metric": metric,
                "group_a": str(group_a),
                "group_b": str(group_b),
                "n_a": len(a),
                "n_b": len(b),
                "mean_a": float(np.mean(a)),
                "mean_b": float(np.mean(b)),
                "median_a": float(np.median(a)),
                "median_b": float(np.median(b)),
                "mann_whitney_u": float(u),
                "p_value": float(p),
                "rank_biserial_effect": effect,
            }
        )

    out = pd.DataFrame(rows)
    out["p_bh"] = benjamini_hochberg(out["p_value"].to_numpy())
    return out


def correlation_table(joined):
    phase1_predictors = [
        "prediction_confidence",
        "shap_top5_share",
        "shap_normalized_entropy",
        "predicted_class_support_share",
        "weighted_context_agreement",
        "top5_weighted_context_agreement",
        "context_contradiction_share",
    ]

    stability_targets = [
        "prediction_same_as_reference_mean",
        "probability_abs_change_mean",
        "topk_jaccard_mean",
        "spearman_abs_shap_rank_mean",
        "shap_cosine_similarity_mean",
        "weighted_sign_agreement_mean",
    ]

    rows = []
    for predictor in phase1_predictors:
        for target in stability_targets:
            valid = joined[[predictor, target]].dropna()
            rho, p = spearmanr(valid[predictor], valid[target])

            rows.append(
                {
                    "phase1_metric": predictor,
                    "stability_metric": target,
                    "n": len(valid),
                    "spearman_rho": float(rho),
                    "p_value": float(p),
                }
            )

    out = pd.DataFrame(rows)
    out["p_bh"] = benjamini_hochberg(out["p_value"].to_numpy())
    return out


def stability_case_average(stability):
    metrics = [
        "prediction_same_as_reference_mean",
        "probability_abs_change_mean",
        "top1_same_mean",
        "topk_jaccard_mean",
        "secondary_topk_jaccard_mean",
        "spearman_abs_shap_rank_mean",
        "shap_cosine_similarity_mean",
        "weighted_sign_agreement_mean",
        "topk_sign_agreement_mean",
    ]

    return (
        stability.groupby(
            [
                "analysis_case_id",
                "outcome",
                "model_correct_reference",
                "attack_category",
            ],
            as_index=False,
        )[metrics]
        .mean()
    )


def make_figures(phase1, stability, joined):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: contextual contradiction by outcome
    outcomes = ["TP", "TN", "FP", "FN"]
    data = [
        phase1.loc[phase1["outcome"].eq(o), "context_contradiction_share"].dropna()
        for o in outcomes
    ]

    plt.figure(figsize=(7, 5))
    plt.boxplot(data, tick_labels=outcomes, showfliers=False)
    plt.ylabel("Context contradiction share")
    plt.xlabel("Reference model outcome")
    plt.title("Contextual contradiction by prediction outcome")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "context_contradiction_by_outcome.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close()

    # Figure 2: prediction agreement vs perturbation fraction
    summary = (
        stability.groupby(["drop_fraction", "model_correct_reference"])[
            "prediction_same_as_reference_mean"
        ]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(7, 5))
    for correctness, label in [(1, "Correct"), (0, "Incorrect")]:
        g = summary[summary["model_correct_reference"].eq(correctness)]
        plt.plot(
            100 * g["drop_fraction"],
            100 * g["prediction_same_as_reference_mean"],
            marker="o",
            label=label,
        )
    plt.xlabel("Training rows removed (%)")
    plt.ylabel("Prediction agreement with reference model (%)")
    plt.title("Prediction stability under training-data removal")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "prediction_stability_by_correctness.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close()

    # Figure 3: contextual contradiction vs SHAP vector stability
    plt.figure(figsize=(7, 5))
    plt.scatter(
        joined["context_contradiction_share"],
        joined["shap_cosine_similarity_mean"],
        alpha=0.45,
        s=18,
    )
    plt.xlabel("Context contradiction share")
    plt.ylabel("Mean SHAP cosine similarity")
    plt.title("Contextual contradiction vs explanation stability")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "contradiction_vs_shap_stability.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close()

    # Figure 4: top-5 overlap by outcome, averaged across fractions
    case_avg = stability_case_average(stability)
    data2 = [
        case_avg.loc[case_avg["outcome"].eq(o), "topk_jaccard_mean"].dropna()
        for o in outcomes
    ]

    plt.figure(figsize=(7, 5))
    plt.boxplot(data2, tick_labels=outcomes, showfliers=False)
    plt.ylabel("Mean top-5 SHAP Jaccard overlap")
    plt.xlabel("Reference model outcome")
    plt.title("Top-feature stability by prediction outcome")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "top5_stability_by_outcome.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close()


def main():
    if not PHASE1_CASES.exists():
        raise FileNotFoundError(f"Missing {PHASE1_CASES}")
    if not STABILITY_PER_CASE.exists():
        raise FileNotFoundError(f"Missing {STABILITY_PER_CASE}")

    phase1 = pd.read_csv(PHASE1_CASES)
    stability = pd.read_csv(STABILITY_PER_CASE)

    phase1["correctness_label"] = phase1["model_correct"].map(
        {1: "correct", 0: "incorrect"}
    )
    stability["correctness_label"] = stability["model_correct_reference"].map(
        {1: "correct", 0: "incorrect"}
    )

    # Phase 1 correct vs incorrect
    phase1_stats = mann_whitney_table(
        phase1,
        "model_correct",
        1,
        0,
        PHASE1_METRICS,
        "phase1_correct_vs_incorrect",
    )
    phase1_stats.to_csv(
        OUTPUT_DIR / "phase1_correct_vs_incorrect_stats.csv",
        index=False,
    )

    # Phase 2 correct vs incorrect within each removal fraction
    phase2_tables = []
    for frac in sorted(stability["drop_fraction"].unique()):
        subset = stability[stability["drop_fraction"].eq(frac)]
        table = mann_whitney_table(
            subset,
            "model_correct_reference",
            1,
            0,
            STABILITY_METRICS,
            f"phase2_correct_vs_incorrect_drop_{frac:.2f}",
        )
        table.insert(1, "drop_fraction", frac)
        phase2_tables.append(table)

    phase2_stats = pd.concat(phase2_tables, ignore_index=True)
    phase2_stats.to_csv(
        OUTPUT_DIR / "phase2_correct_vs_incorrect_stats.csv",
        index=False,
    )

    # Collapse the three perturbation levels to a per-case stability profile.
    case_avg = stability_case_average(stability)
    joined = phase1.merge(
        case_avg,
        on="analysis_case_id",
        how="inner",
        suffixes=("_phase1", "_stability"),
    )

    joined.to_csv(
        OUTPUT_DIR / "combined_phase1_phase2_case_metrics.csv",
        index=False,
    )

    correlations = correlation_table(joined)
    correlations.to_csv(
        OUTPUT_DIR / "phase1_phase2_correlations.csv",
        index=False,
    )

    # Concise outcome-level synthesis
    outcome_phase1 = (
        phase1.groupby("outcome")[
            [
                "prediction_confidence",
                "shap_top5_share",
                "shap_normalized_entropy",
                "predicted_class_support_share",
                "weighted_context_agreement",
                "context_contradiction_share",
            ]
        ]
        .mean()
        .reset_index()
    )

    outcome_phase2 = (
        case_avg.groupby("outcome")[
            [
                "prediction_same_as_reference_mean",
                "probability_abs_change_mean",
                "topk_jaccard_mean",
                "spearman_abs_shap_rank_mean",
                "shap_cosine_similarity_mean",
                "weighted_sign_agreement_mean",
            ]
        ]
        .mean()
        .reset_index()
    )

    outcome_synthesis = outcome_phase1.merge(
        outcome_phase2,
        on="outcome",
        how="outer",
    )
    outcome_synthesis.to_csv(
        OUTPUT_DIR / "combined_outcome_synthesis.csv",
        index=False,
    )

    make_figures(phase1, stability, joined)

    # Small machine-readable report of central results.
    central_correlations = correlations[
        correlations["phase1_metric"].isin(
            [
                "context_contradiction_share",
                "shap_top5_share",
                "shap_normalized_entropy",
                "prediction_confidence",
            ]
        )
    ].copy()

    report = {
        "n_phase1_cases": int(len(phase1)),
        "n_joined_cases": int(len(joined)),
        "drop_fractions": sorted(
            [float(x) for x in stability["drop_fraction"].unique()]
        ),
        "interpretation_notes": [
            (
                "The stability sample is intentionally enriched with reference-model "
                "errors, so variant accuracy on this sample must not be reported as "
                "overall classifier accuracy."
            ),
            (
                "Top-k sign agreement is constant at 1.0 in the current experiment "
                "and is therefore not useful as a discriminating result."
            ),
            (
                "Contextual agreement/contradiction is a proposed study metric, not "
                "an established probability or external XAI score."
            ),
        ],
    }

    (
        OUTPUT_DIR / "phase3_synthesis_config.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nCentral outcome synthesis:")
    print(outcome_synthesis.to_string(index=False))

    print("\nStrongest Phase-1/Phase-2 correlations by absolute rho:")
    print(
        central_correlations.reindex(
            central_correlations["spearman_rho"].abs().sort_values(
                ascending=False
            ).index
        )
        .head(15)
        .to_string(index=False)
    )

    print("\nSaved:")
    for name in [
        "phase1_correct_vs_incorrect_stats.csv",
        "phase2_correct_vs_incorrect_stats.csv",
        "combined_phase1_phase2_case_metrics.csv",
        "phase1_phase2_correlations.csv",
        "combined_outcome_synthesis.csv",
        "phase3_synthesis_config.json",
    ]:
        print(f"  - outputs/{name}")

    print("  - outputs/figures/context_contradiction_by_outcome.png")
    print("  - outputs/figures/prediction_stability_by_correctness.png")
    print("  - outputs/figures/contradiction_vs_shap_stability.png")
    print("  - outputs/figures/top5_stability_by_outcome.png")


if __name__ == "__main__":
    main()
