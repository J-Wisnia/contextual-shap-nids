from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from config import RAW_DATA_DIR, MODELS_DIR, OUTPUT_DIR, RANDOM_SEED

MODEL_FILE = MODELS_DIR / "dedup_random_forest.joblib"
SPLIT_FILE = OUTPUT_DIR / "dedup_split_indices.npz"
PREDICTION_FILE = OUTPUT_DIR / "dedup_model_predictions.csv"
TARGET = "Label"
ATTACK_META = "Attack"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--per-outcome", type=int, default=500)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--context-temperature", type=float, default=2.0)
    return p.parse_args()


def find_csv():
    csvs = sorted(RAW_DATA_DIR.glob("*.csv"))
    if len(csvs) != 1:
        raise RuntimeError(f"Expected exactly one CSV in {RAW_DATA_DIR}; found {len(csvs)}.")
    return csvs[0]


def add_outcome(df):
    out = df.copy()
    conditions = [
        (out.true_label == 1) & (out.predicted_label == 1),
        (out.true_label == 0) & (out.predicted_label == 0),
        (out.true_label == 0) & (out.predicted_label == 1),
        (out.true_label == 1) & (out.predicted_label == 0),
    ]
    out["outcome"] = np.select(conditions, ["TP", "TN", "FP", "FN"], default="UNK")
    out["model_correct"] = (out.true_label == out.predicted_label).astype("uint8")
    return out


def select_cases(predictions, per_outcome):
    test = add_outcome(predictions[predictions["split"].eq("test")].copy())
    selected = []
    for outcome in ["TP", "TN", "FP", "FN"]:
        g = test[test.outcome.eq(outcome)].copy()
        n = min(per_outcome, len(g))
        sample = g.copy() if n == len(g) else g.sample(n=n, random_state=RANDOM_SEED)
        selected.append(sample)
    result = pd.concat(selected, ignore_index=True)
    result["analysis_case_id"] = [
        f"{r.outcome}_{int(r.dedup_row_id)}" for r in result.itertuples()
    ]
    return result[
        [
            "analysis_case_id", "dedup_row_id", "split", "true_label",
            "attack_category", "predicted_label", "attack_probability",
            "correct", "outcome", "model_correct",
        ]
    ].copy()


def positive_class_shap_values(explainer, X):
    raw = explainer.shap_values(X)
    if isinstance(raw, list):
        values = np.asarray(raw[1])
    else:
        arr = np.asarray(raw)
        if arr.ndim == 2:
            values = arr
        elif arr.ndim == 3 and arr.shape[-1] == 2:
            values = arr[:, :, 1]
        elif arr.ndim == 3 and arr.shape[0] == 2:
            values = arr[1]
        else:
            raise RuntimeError(f"Unexpected SHAP value shape: {arr.shape}")

    expected = explainer.expected_value
    if isinstance(expected, (list, tuple, np.ndarray)):
        exp = np.asarray(expected).reshape(-1)
        base_value = float(exp[1] if len(exp) > 1 else exp[0])
    else:
        base_value = float(expected)
    return values, base_value


def make_reference_stats(train, feature_columns):
    rows = []
    for feature in feature_columns:
        for label, class_name in [(0, "benign"), (1, "attack")]:
            values = train.loc[train[TARGET].eq(label), feature].to_numpy(dtype=float)
            q05, q25, med, q75, q95 = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
            std = float(np.std(values))
            iqr = float(q75 - q25)
            if iqr > 1e-12:
                scale = iqr
                source = "IQR"
            elif std > 1e-12:
                scale = std
                source = "STD"
            else:
                scale = 1.0
                source = "CONSTANT_FALLBACK"
            rows.append(
                {
                    "feature": feature,
                    "reference_class": class_name,
                    "n": len(values),
                    "mean": float(np.mean(values)),
                    "std": std,
                    "q05": float(q05),
                    "q25": float(q25),
                    "median": float(med),
                    "q75": float(q75),
                    "q95": float(q95),
                    "iqr": iqr,
                    "robust_scale": float(scale),
                    "scale_source": source,
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                }
            )
    return pd.DataFrame(rows)


def ref_lookup(reference_df):
    d = {}
    for r in reference_df.itertuples(index=False):
        label = 0 if r.reference_class == "benign" else 1
        d[(r.feature, label)] = {"median": float(r.median), "scale": float(r.robust_scale)}
    return d


def context_values(value, feature, lookup, temperature):
    b = lookup[(feature, 0)]
    a = lookup[(feature, 1)]
    d_b = abs(value - b["median"]) / b["scale"]
    d_a = abs(value - a["median"]) / a["scale"]
    margin = d_b - d_a
    signal = np.tanh(margin / temperature)
    return float(d_b), float(d_a), float(margin), float(signal)


def normalized_entropy(weights):
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    p = weights / total
    p = p[p > 0]
    if len(p) <= 1:
        return 0.0
    return float(-np.sum(p * np.log(p)) / np.log(len(weights)))


def share(weights, mask):
    total = float(weights.sum())
    return 0.0 if total <= 0 else float(weights[mask].sum() / total)


def summarize(case_df, group_cols):
    metric_cols = [
        "attack_probability",
        "prediction_confidence",
        "shap_top1_share",
        "shap_top3_share",
        "shap_top5_share",
        "shap_normalized_entropy",
        "predicted_class_support_share",
        "weighted_context_agreement",
        "top5_weighted_context_agreement",
        "context_contradiction_share",
    ]
    rows = []
    for key, g in case_df.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = {c: v for c, v in zip(group_cols, key)}
        row["n"] = len(g)
        for metric in metric_cols:
            vals = g[metric].dropna()
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_median"] = float(vals.median())
            row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()

    for required in [MODEL_FILE, SPLIT_FILE, PREDICTION_FILE]:
        if not required.exists():
            raise FileNotFoundError(f"Missing required file: {required}")

    bundle = joblib.load(MODEL_FILE)
    model = bundle["model"]
    feature_columns = list(bundle["feature_columns"])
    rep_idx = np.asarray(bundle["representative_original_indices"], dtype=np.int64)

    split = np.load(SPLIT_FILE)
    train_fit_idx = split["train_fit_idx"]
    predictions = pd.read_csv(PREDICTION_FILE)

    sample_manifest = select_cases(predictions, args.per_outcome)
    sample_manifest.to_csv(OUTPUT_DIR / "explanation_sample_manifest.csv", index=False)

    print("Analysis sample:")
    print(sample_manifest["outcome"].value_counts().reindex(["TP","TN","FP","FN"]).fillna(0).astype(int))

    raw_path = find_csv()
    dtype_map = {c: "float32" for c in feature_columns}
    dtype_map[TARGET] = "uint8"
    dtype_map[ATTACK_META] = "category"

    print("\nReading raw dataset ...")
    raw = pd.read_csv(
        raw_path,
        usecols=feature_columns + [TARGET, ATTACK_META],
        dtype=dtype_map,
        low_memory=False,
    )

    dedup = raw.iloc[rep_idx].reset_index(drop=True)
    train = dedup.iloc[train_fit_idx].copy()

    print("Building class-conditional reference statistics ...")
    reference_df = make_reference_stats(train, feature_columns)
    reference_df.to_csv(OUTPUT_DIR / "large_context_reference_stats.csv", index=False)
    lookup = ref_lookup(reference_df)

    selected_idx = sample_manifest["dedup_row_id"].astype(int).to_numpy()
    X_cases = dedup.iloc[selected_idx][feature_columns].copy()

    labels_check = dedup.iloc[selected_idx][TARGET].to_numpy()
    if not np.array_equal(labels_check, sample_manifest["true_label"].to_numpy()):
        raise RuntimeError("Reconstructed labels do not match saved predictions.")

    print(f"Computing SHAP values for {len(X_cases):,} cases ...")
    explainer = shap.TreeExplainer(model)
    shap_values, base_value = positive_class_shap_values(explainer, X_cases)

    feature_rows = []
    case_rows = []

    for i, meta in sample_manifest.reset_index(drop=True).iterrows():
        svals = np.asarray(shap_values[i], dtype=float)
        abs_s = np.abs(svals)
        total = float(abs_s.sum())
        order = np.argsort(abs_s)[::-1]
        agreements = np.zeros(len(feature_columns), dtype=float)

        for j, feature in enumerate(feature_columns):
            value = float(X_cases.iloc[i, j])
            d_b, d_a, margin, signal = context_values(
                value, feature, lookup, args.context_temperature
            )
            agreement = float(np.sign(svals[j]) * signal)
            agreements[j] = agreement

            feature_rows.append(
                {
                    "analysis_case_id": meta["analysis_case_id"],
                    "dedup_row_id": int(meta["dedup_row_id"]),
                    "outcome": meta["outcome"],
                    "model_correct": int(meta["model_correct"]),
                    "true_label": int(meta["true_label"]),
                    "attack_category": meta["attack_category"],
                    "predicted_label": int(meta["predicted_label"]),
                    "attack_probability": float(meta["attack_probability"]),
                    "feature": feature,
                    "feature_value": value,
                    "shap_value_attack": float(svals[j]),
                    "abs_shap_value": float(abs_s[j]),
                    "shap_rank": int(np.where(order == j)[0][0] + 1),
                    "robust_distance_benign": d_b,
                    "robust_distance_attack": d_a,
                    "context_raw_margin": margin,
                    "context_attack_signal": signal,
                    "feature_context_agreement": agreement,
                }
            )

        if total > 0:
            weighted_agreement = float(np.sum(abs_s * agreements) / total)
            top5 = order[:5]
            top5_total = float(abs_s[top5].sum())
            top5_agreement = float(
                np.sum(abs_s[top5] * agreements[top5]) / top5_total
            ) if top5_total > 0 else 0.0
        else:
            weighted_agreement = 0.0
            top5_agreement = 0.0

        predicted_attack = int(meta["predicted_label"]) == 1
        support_mask = svals > 0 if predicted_attack else svals < 0
        contradiction_mask = agreements < 0

        case_rows.append(
            {
                **meta.to_dict(),
                "shap_base_value": base_value,
                "prediction_confidence": abs(float(meta["attack_probability"]) - 0.5) * 2,
                "shap_total_abs": total,
                "shap_top1_share": float(abs_s[order[:1]].sum() / total) if total > 0 else 0.0,
                "shap_top3_share": float(abs_s[order[:3]].sum() / total) if total > 0 else 0.0,
                "shap_top5_share": float(abs_s[order[:5]].sum() / total) if total > 0 else 0.0,
                "shap_normalized_entropy": normalized_entropy(abs_s),
                "predicted_class_support_share": share(abs_s, support_mask),
                "weighted_context_agreement": weighted_agreement,
                "top5_weighted_context_agreement": top5_agreement,
                "context_contradiction_share": share(abs_s, contradiction_mask),
            }
        )

    feature_df = pd.DataFrame(feature_rows)
    case_df = pd.DataFrame(case_rows)

    feature_df.to_csv(OUTPUT_DIR / "explanation_feature_metrics.csv", index=False)
    case_df.to_csv(OUTPUT_DIR / "explanation_case_metrics.csv", index=False)

    top_df = feature_df[feature_df.shap_rank <= args.top_k].sort_values(
        ["analysis_case_id", "shap_rank"]
    )
    top_df.to_csv(OUTPUT_DIR / "explanation_top_features.csv", index=False)

    outcome_summary = summarize(case_df, ["outcome"])
    outcome_summary.to_csv(OUTPUT_DIR / "explanation_outcome_summary.csv", index=False)

    correctness_summary = summarize(case_df, ["model_correct"])
    correctness_summary["correctness_label"] = correctness_summary["model_correct"].map(
        {0: "incorrect", 1: "correct"}
    )
    correctness_summary.to_csv(
        OUTPUT_DIR / "explanation_correctness_summary.csv", index=False
    )

    family_summary = summarize(case_df, ["attack_category", "outcome"])
    family_summary.to_csv(
        OUTPUT_DIR / "explanation_attack_family_summary.csv", index=False
    )

    prevalence_rows = []
    for outcome, g in top_df.groupby("outcome"):
        n_cases = g["analysis_case_id"].nunique()
        counts = g.groupby("feature")["analysis_case_id"].nunique().sort_values(ascending=False)
        for feature, count in counts.items():
            prevalence_rows.append(
                {
                    "outcome": outcome,
                    "feature": feature,
                    "cases_with_feature_in_top_k": int(count),
                    "n_cases": int(n_cases),
                    "prevalence": float(count / n_cases),
                    "top_k": int(args.top_k),
                }
            )
    pd.DataFrame(prevalence_rows).to_csv(
        OUTPUT_DIR / "top_feature_prevalence_by_outcome.csv", index=False
    )

    config = {
        "dataset": raw_path.name,
        "random_seed": RANDOM_SEED,
        "per_outcome_target": args.per_outcome,
        "sample_counts": sample_manifest["outcome"].value_counts().to_dict(),
        "top_k": args.top_k,
        "context_temperature": args.context_temperature,
        "context_metric_definition": (
            "Robust distance to benign/attack medians is scaled by class IQR "
            "(std fallback). context_attack_signal=tanh((d_benign-d_attack)/temperature). "
            "feature_context_agreement=sign(SHAP)*context_attack_signal. "
            "Case-level agreement is absolute-SHAP-weighted. This is a proposed "
            "study metric, not a probability or established external XAI metric."
        ),
    }
    (OUTPUT_DIR / "explanation_analysis_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    print("\nOutcome summary:")
    cols = [
        "outcome", "n", "prediction_confidence_mean",
        "shap_top5_share_mean", "shap_normalized_entropy_mean",
        "weighted_context_agreement_mean",
        "top5_weighted_context_agreement_mean",
        "context_contradiction_share_mean",
    ]
    print(outcome_summary[cols].to_string(index=False))

    print("\nCorrect vs incorrect:")
    cols2 = [
        "correctness_label", "n", "prediction_confidence_mean",
        "shap_top5_share_mean", "shap_normalized_entropy_mean",
        "weighted_context_agreement_mean",
        "top5_weighted_context_agreement_mean",
        "context_contradiction_share_mean",
    ]
    print(correctness_summary[cols2].to_string(index=False))

    print("\nSaved Phase-1 outputs in outputs/.")


if __name__ == "__main__":
    main()
