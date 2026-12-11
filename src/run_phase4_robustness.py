from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from config import OUTPUT_DIR


INPUT_FILE = OUTPUT_DIR / "combined_phase1_phase2_case_metrics.csv"
PHASE4_DIR = OUTPUT_DIR / "phase4_robustness"
FIGURE_DIR = PHASE4_DIR / "figures"

CONTEXT_METRIC = "context_contradiction_share"

STABILITY_METRICS = [
    "prediction_same_as_reference_mean",
    "probability_abs_change_mean",
    "topk_jaccard_mean",
    "spearman_abs_shap_rank_mean",
    "shap_cosine_similarity_mean",
    "weighted_sign_agreement_mean",
]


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


def get_col(df, preferred, fallback=None):
    if preferred in df.columns:
        return preferred
    if fallback and fallback in df.columns:
        return fallback
    raise KeyError(
        f"Could not find required column '{preferred}'"
        + (f" or '{fallback}'" if fallback else "")
    )


def partial_spearman(df, x, y, controls):
    cols = [x, y] + controls
    d = df[cols].dropna().copy()

    # Rank-transform continuous variables.
    x_rank = rankdata(d[x].to_numpy())
    y_rank = rankdata(d[y].to_numpy())

    control_matrix = []
    for c in controls:
        vals = d[c].to_numpy()
        unique = pd.Series(vals).dropna().unique()
        if len(unique) <= 2:
            transformed = vals.astype(float)
        else:
            transformed = rankdata(vals)
        control_matrix.append(transformed)

    if control_matrix:
        C = np.column_stack(control_matrix)
        C = np.column_stack([np.ones(len(d)), C])

        beta_x, *_ = np.linalg.lstsq(C, x_rank, rcond=None)
        beta_y, *_ = np.linalg.lstsq(C, y_rank, rcond=None)

        resid_x = x_rank - C @ beta_x
        resid_y = y_rank - C @ beta_y
    else:
        resid_x = x_rank
        resid_y = y_rank

    r, p = pearsonr(resid_x, resid_y)
    return len(d), float(r), float(p)


def stratified_correlations(df, correctness_col, outcome_col):
    rows = []

    strata = [
        ("all", None, None),
        ("correct", correctness_col, 1),
        ("incorrect", correctness_col, 0),
    ]

    for outcome in ["TP", "TN", "FP", "FN"]:
        strata.append((outcome, outcome_col, outcome))

    for stratum_name, col, value in strata:
        subset = df if col is None else df[df[col].eq(value)]

        for metric in STABILITY_METRICS:
            valid = subset[[CONTEXT_METRIC, metric]].dropna()
            rho, p = spearmanr(
                valid[CONTEXT_METRIC],
                valid[metric],
            )

            rows.append(
                {
                    "stratum": stratum_name,
                    "n": len(valid),
                    "context_metric": CONTEXT_METRIC,
                    "stability_metric": metric,
                    "spearman_rho": float(rho),
                    "p_value": float(p),
                }
            )

    out = pd.DataFrame(rows)
    out["p_bh"] = benjamini_hochberg(out["p_value"].to_numpy())
    return out


def adjusted_correlations(df, confidence_col, correctness_col):
    rows = []

    control_sets = {
        "confidence_only": [confidence_col],
        "confidence_and_correctness": [
            confidence_col,
            correctness_col,
        ],
    }

    # Secondary robustness model: additionally control for explanation
    # diffuseness.
    entropy_col = get_col(
        df,
        "shap_normalized_entropy",
        "shap_normalized_entropy_phase1",
    )
    control_sets["confidence_correctness_entropy"] = [
        confidence_col,
        correctness_col,
        entropy_col,
    ]

    for control_name, controls in control_sets.items():
        for metric in STABILITY_METRICS:
            n, r, p = partial_spearman(
                df,
                CONTEXT_METRIC,
                metric,
                controls,
            )

            rows.append(
                {
                    "analysis": control_name,
                    "n": n,
                    "context_metric": CONTEXT_METRIC,
                    "stability_metric": metric,
                    "controls": ";".join(controls),
                    "partial_spearman_rho": r,
                    "p_value": p,
                }
            )

    out = pd.DataFrame(rows)
    out["p_bh"] = benjamini_hochberg(out["p_value"].to_numpy())
    return out


def make_summary(stratified, adjusted):
    focus_metrics = [
        "probability_abs_change_mean",
        "topk_jaccard_mean",
        "shap_cosine_similarity_mean",
    ]

    rows = []

    for metric in focus_metrics:
        all_row = stratified[
            (stratified["stratum"].eq("all"))
            & (stratified["stability_metric"].eq(metric))
        ].iloc[0]

        correct_row = stratified[
            (stratified["stratum"].eq("correct"))
            & (stratified["stability_metric"].eq(metric))
        ].iloc[0]

        incorrect_row = stratified[
            (stratified["stratum"].eq("incorrect"))
            & (stratified["stability_metric"].eq(metric))
        ].iloc[0]

        adjusted_row = adjusted[
            (adjusted["analysis"].eq("confidence_and_correctness"))
            & (adjusted["stability_metric"].eq(metric))
        ].iloc[0]

        adjusted_entropy_row = adjusted[
            (adjusted["analysis"].eq("confidence_correctness_entropy"))
            & (adjusted["stability_metric"].eq(metric))
        ].iloc[0]

        rows.append(
            {
                "stability_metric": metric,
                "unadjusted_rho": all_row["spearman_rho"],
                "unadjusted_p_bh": all_row["p_bh"],
                "correct_only_rho": correct_row["spearman_rho"],
                "incorrect_only_rho": incorrect_row["spearman_rho"],
                "partial_rho_confidence_correctness": adjusted_row[
                    "partial_spearman_rho"
                ],
                "partial_p_bh_confidence_correctness": adjusted_row["p_bh"],
                "partial_rho_plus_entropy": adjusted_entropy_row[
                    "partial_spearman_rho"
                ],
                "partial_p_bh_plus_entropy": adjusted_entropy_row["p_bh"],
            }
        )

    return pd.DataFrame(rows)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing Phase-3 case-level file: {INPUT_FILE}"
        )

    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    correctness_col = get_col(
        df,
        "model_correct",
        "model_correct_phase1",
    )
    outcome_col = get_col(
        df,
        "outcome",
        "outcome_phase1",
    )
    confidence_col = get_col(
        df,
        "prediction_confidence",
        "prediction_confidence_phase1",
    )

    if CONTEXT_METRIC not in df.columns:
        # Defensive fallback if Phase 3 merge added a suffix.
        context_fallback = CONTEXT_METRIC + "_phase1"
        if context_fallback in df.columns:
            df[CONTEXT_METRIC] = df[context_fallback]
        else:
            raise KeyError(
                f"Missing required context metric: {CONTEXT_METRIC}"
            )

    stratified = stratified_correlations(
        df,
        correctness_col,
        outcome_col,
    )
    stratified.to_csv(
        PHASE4_DIR / "stratified_context_stability_correlations.csv",
        index=False,
    )

    adjusted = adjusted_correlations(
        df,
        confidence_col,
        correctness_col,
    )
    adjusted.to_csv(
        PHASE4_DIR / "partial_context_stability_correlations.csv",
        index=False,
    )

    summary = make_summary(stratified, adjusted)
    summary.to_csv(
        PHASE4_DIR / "phase4_key_results.csv",
        index=False,
    )

    config = {
        "input_file": str(INPUT_FILE),
        "output_directory": str(PHASE4_DIR),
        "n_cases": int(len(df)),
        "context_metric": CONTEXT_METRIC,
        "stability_metrics": STABILITY_METRICS,
        "analyses": {
            "stratified_spearman": [
                "all",
                "correct",
                "incorrect",
                "TP",
                "TN",
                "FP",
                "FN",
            ],
            "partial_spearman_controls": [
                "prediction confidence",
                "prediction confidence + model correctness",
                (
                    "prediction confidence + model correctness + "
                    "SHAP normalized entropy"
                ),
            ],
        },
        "interpretation": (
            "This robustness phase tests whether contextual contradiction remains "
            "associated with explanation instability after accounting for model "
            "confidence, correctness, and (secondarily) explanation diffuseness. "
            "Partial Spearman correlations are computed by rank-transforming "
            "variables, residualizing the ranked context and stability variables "
            "against the stated controls, and correlating the residuals."
        ),
        "cautions": [
            "FN-specific estimates use only 38 reference false negatives.",
            "Association does not imply that contextual contradiction causes instability.",
            "The contextual contradiction measure is a proposed study metric.",
        ],
    }

    (PHASE4_DIR / "phase4_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\nPhase 4 key results:")
    print(summary.to_string(index=False))

    print("\nSaved all new Phase-4 files under:")
    print(f"  {PHASE4_DIR}")

    print("\nFiles:")
    for name in [
        "stratified_context_stability_correlations.csv",
        "partial_context_stability_correlations.csv",
        "phase4_key_results.csv",
        "phase4_config.json",
    ]:
        print(f"  - {PHASE4_DIR.name}/{name}")


if __name__ == "__main__":
    main()
