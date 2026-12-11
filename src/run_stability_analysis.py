from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from config import RAW_DATA_DIR, MODELS_DIR, OUTPUT_DIR, RANDOM_SEED


MODEL_FILE = MODELS_DIR / "dedup_random_forest.joblib"
SPLIT_FILE = OUTPUT_DIR / "dedup_split_indices.npz"
PREDICTION_FILE = OUTPUT_DIR / "dedup_model_predictions.csv"
SAMPLE_FILE = OUTPUT_DIR / "explanation_sample_manifest.csv"

TARGET = "Label"
ATTACK_META = "Attack"


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Phase-2 explanation stability under controlled stratified "
            "training-data removal."
        )
    )
    p.add_argument(
        "--drop-fractions",
        type=float,
        nargs="+",
        default=[0.01, 0.05, 0.10],
        help="Fractions of the training-fit set removed in each perturbation.",
    )
    p.add_argument(
        "--replicates",
        type=int,
        default=5,
        help="Independent row-removal replicates per drop fraction.",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Primary top-k size for explanation overlap.",
    )
    p.add_argument(
        "--secondary-top-k",
        type=int,
        default=10,
        help="Secondary top-k size for explanation overlap.",
    )
    p.add_argument(
        "--max-cases-per-outcome",
        type=int,
        default=0,
        help=(
            "Optional cap for TP/TN/FP/FN cases, useful for smoke tests. "
            "0 uses the complete Phase-1 sample."
        ),
    )
    return p.parse_args()


def find_csv():
    csvs = sorted(RAW_DATA_DIR.glob("*.csv"))
    if len(csvs) != 1:
        raise RuntimeError(
            f"Expected exactly one CSV in {RAW_DATA_DIR}; found {len(csvs)}."
        )
    return csvs[0]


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
            raise RuntimeError(
                f"Unexpected SHAP value shape: {arr.shape}"
            )

    return values


def stratified_keep_indices(train_idx, y, drop_fraction, seed):
    if not (0 < drop_fraction < 1):
        raise ValueError(
            f"drop_fraction must be between 0 and 1; got {drop_fraction}"
        )

    keep_fraction = 1.0 - drop_fraction

    kept, _ = train_test_split(
        train_idx,
        train_size=keep_fraction,
        stratify=y[train_idx],
        random_state=seed,
    )

    return np.sort(kept)


def jaccard_topk(a, b, k):
    a_set = set(np.argsort(np.abs(a))[::-1][:k].tolist())
    b_set = set(np.argsort(np.abs(b))[::-1][:k].tolist())

    union = a_set | b_set
    if not union:
        return 1.0

    return len(a_set & b_set) / len(union)


def rank_stability(a, b):
    # Rank by absolute attribution magnitude. Larger absolute SHAP receives
    # rank 1. Ties receive average ranks.
    rank_a = rankdata(-np.abs(a), method="average")
    rank_b = rankdata(-np.abs(b), method="average")

    rho = spearmanr(rank_a, rank_b).statistic
    if np.isnan(rho):
        return 1.0 if np.allclose(a, b) else 0.0
    return float(rho)


def cosine_similarity(a, b):
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-15:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.dot(a, b) / denom)


def weighted_sign_agreement(reference, variant):
    weights = np.abs(reference)
    total = float(weights.sum())

    if total <= 1e-15:
        return 1.0 if np.allclose(reference, variant) else 0.0

    ref_sign = np.sign(reference)
    var_sign = np.sign(variant)

    same = ref_sign == var_sign
    return float(weights[same].sum() / total)


def topk_sign_agreement(reference, variant, k):
    idx = np.argsort(np.abs(reference))[::-1][:k]
    if len(idx) == 0:
        return 1.0
    return float(
        np.mean(np.sign(reference[idx]) == np.sign(variant[idx]))
    )


def summarize(df, group_cols):
    metric_cols = [
        "prediction_same_as_reference",
        "variant_correct",
        "probability_abs_change",
        "top1_same",
        "topk_jaccard",
        "secondary_topk_jaccard",
        "spearman_abs_shap_rank",
        "shap_cosine_similarity",
        "weighted_sign_agreement",
        "topk_sign_agreement",
    ]

    rows = []
    for key, g in df.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)

        row = {c: v for c, v in zip(group_cols, key)}
        row["n"] = int(len(g))

        for metric in metric_cols:
            values = g[metric].dropna()
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_median"] = float(values.median())
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )

        rows.append(row)

    return pd.DataFrame(rows)


def limit_cases(sample, max_per_outcome):
    if max_per_outcome <= 0:
        return sample.copy()

    parts = []
    for outcome in ["TP", "TN", "FP", "FN"]:
        g = sample[sample["outcome"].eq(outcome)].copy()
        n = min(max_per_outcome, len(g))
        if n == len(g):
            parts.append(g)
        else:
            parts.append(
                g.sample(
                    n=n,
                    random_state=RANDOM_SEED,
                )
            )

    return pd.concat(parts, ignore_index=True)


def main():
    args = parse_args()

    for required in [
        MODEL_FILE,
        SPLIT_FILE,
        PREDICTION_FILE,
        SAMPLE_FILE,
    ]:
        if not required.exists():
            raise FileNotFoundError(
                f"Missing required file: {required}"
            )

    bundle = joblib.load(MODEL_FILE)
    reference_model = bundle["model"]
    feature_columns = list(bundle["feature_columns"])
    representative_original_indices = np.asarray(
        bundle["representative_original_indices"],
        dtype=np.int64,
    )

    splits = np.load(SPLIT_FILE)
    train_fit_idx = np.asarray(
        splits["train_fit_idx"],
        dtype=np.int64,
    )

    sample = pd.read_csv(SAMPLE_FILE)
    sample = limit_cases(
        sample,
        args.max_cases_per_outcome,
    ).reset_index(drop=True)

    print("Stability sample:")
    print(
        sample["outcome"]
        .value_counts()
        .reindex(["TP", "TN", "FP", "FN"])
        .fillna(0)
        .astype(int)
        .to_string()
    )

    raw_path = find_csv()

    dtype_map = {
        feature: "float32"
        for feature in feature_columns
    }
    dtype_map[TARGET] = "uint8"
    dtype_map[ATTACK_META] = "category"

    print("\nReading dataset ...")
    raw = pd.read_csv(
        raw_path,
        usecols=feature_columns + [TARGET, ATTACK_META],
        dtype=dtype_map,
        low_memory=False,
    )

    dedup = raw.iloc[
        representative_original_indices
    ].reset_index(drop=True)

    y = dedup[TARGET].to_numpy(dtype=np.uint8)

    case_idx = sample[
        "dedup_row_id"
    ].astype(int).to_numpy()

    X_cases = dedup.iloc[
        case_idx
    ][feature_columns].copy()

    labels_check = dedup.iloc[
        case_idx
    ][TARGET].to_numpy()

    if not np.array_equal(
        labels_check,
        sample["true_label"].to_numpy(),
    ):
        raise RuntimeError(
            "Phase-1 sample labels do not match reconstructed rows."
        )

    # Reference predictions and explanations.
    print("Computing reference-model SHAP explanations ...")
    reference_probability = reference_model.predict_proba(
        X_cases
    )[:, 1]
    reference_prediction = (
        reference_probability >= 0.5
    ).astype(np.uint8)

    reference_explainer = shap.TreeExplainer(
        reference_model
    )
    reference_shap = positive_class_shap_values(
        reference_explainer,
        X_cases,
    )

    reference_top1 = np.argmax(
        np.abs(reference_shap),
        axis=1,
    )

    baseline_params = reference_model.get_params()

    rows = []
    replicate_rows = []

    for drop_fraction in args.drop_fractions:
        if not (0 < drop_fraction < 1):
            raise ValueError(
                f"Invalid drop fraction: {drop_fraction}"
            )

        for replicate in range(args.replicates):
            perturb_seed = (
                RANDOM_SEED
                + int(round(drop_fraction * 10000)) * 100
                + replicate
                + 1
            )

            kept_idx = stratified_keep_indices(
                train_fit_idx,
                y,
                drop_fraction,
                perturb_seed,
            )


            params = baseline_params.copy()
            params["verbose"] = 0
            variant = RandomForestClassifier(
                **params
            )

            print(
                f"\nTraining drop={drop_fraction:.0%}, "
                f"replicate={replicate + 1}/{args.replicates}, "
                f"rows={len(kept_idx):,}"
            )

            variant.fit(
                dedup.iloc[kept_idx][feature_columns],
                y[kept_idx],
            )

            variant_probability = variant.predict_proba(
                X_cases
            )[:, 1]
            variant_prediction = (
                variant_probability >= 0.5
            ).astype(np.uint8)

            variant_explainer = shap.TreeExplainer(
                variant
            )
            variant_shap = positive_class_shap_values(
                variant_explainer,
                X_cases,
            )

            variant_top1 = np.argmax(
                np.abs(variant_shap),
                axis=1,
            )

            pred_same_values = (
                variant_prediction == reference_prediction
            ).astype(np.uint8)

            variant_correct_values = (
                variant_prediction
                == sample["true_label"].to_numpy()
            ).astype(np.uint8)

            replicate_rows.append(
                {
                    "drop_fraction": float(drop_fraction),
                    "replicate": int(replicate + 1),
                    "perturb_seed": int(perturb_seed),
                    "kept_train_rows": int(len(kept_idx)),
                    "removed_train_rows": int(
                        len(train_fit_idx) - len(kept_idx)
                    ),
                    "prediction_agreement_rate": float(
                        pred_same_values.mean()
                    ),
                    "variant_accuracy_on_stability_sample": float(
                        variant_correct_values.mean()
                    ),
                    "mean_probability_abs_change": float(
                        np.mean(
                            np.abs(
                                variant_probability
                                - reference_probability
                            )
                        )
                    ),
                }
            )

            for i, meta in sample.iterrows():
                ref_vec = np.asarray(
                    reference_shap[i],
                    dtype=float,
                )
                var_vec = np.asarray(
                    variant_shap[i],
                    dtype=float,
                )

                rows.append(
                    {
                        "analysis_case_id": meta[
                            "analysis_case_id"
                        ],
                        "dedup_row_id": int(
                            meta["dedup_row_id"]
                        ),
                        "outcome": meta["outcome"],
                        "model_correct_reference": int(
                            meta["model_correct"]
                        ),
                        "true_label": int(
                            meta["true_label"]
                        ),
                        "attack_category": meta[
                            "attack_category"
                        ],
                        "drop_fraction": float(
                            drop_fraction
                        ),
                        "replicate": int(
                            replicate + 1
                        ),
                        "perturb_seed": int(
                            perturb_seed
                        ),
                        "reference_probability": float(
                            reference_probability[i]
                        ),
                        "variant_probability": float(
                            variant_probability[i]
                        ),
                        "probability_abs_change": float(
                            abs(
                                variant_probability[i]
                                - reference_probability[i]
                            )
                        ),
                        "reference_prediction": int(
                            reference_prediction[i]
                        ),
                        "variant_prediction": int(
                            variant_prediction[i]
                        ),
                        "prediction_same_as_reference": int(
                            pred_same_values[i]
                        ),
                        "variant_correct": int(
                            variant_correct_values[i]
                        ),
                        "top1_same": int(
                            reference_top1[i]
                            == variant_top1[i]
                        ),
                        "topk_jaccard": float(
                            jaccard_topk(
                                ref_vec,
                                var_vec,
                                args.top_k,
                            )
                        ),
                        "secondary_topk_jaccard": float(
                            jaccard_topk(
                                ref_vec,
                                var_vec,
                                args.secondary_top_k,
                            )
                        ),
                        "spearman_abs_shap_rank": float(
                            rank_stability(
                                ref_vec,
                                var_vec,
                            )
                        ),
                        "shap_cosine_similarity": float(
                            cosine_similarity(
                                ref_vec,
                                var_vec,
                            )
                        ),
                        "weighted_sign_agreement": float(
                            weighted_sign_agreement(
                                ref_vec,
                                var_vec,
                            )
                        ),
                        "topk_sign_agreement": float(
                            topk_sign_agreement(
                                ref_vec,
                                var_vec,
                                args.top_k,
                            )
                        ),
                    }
                )

    stability = pd.DataFrame(rows)
    replicate_df = pd.DataFrame(replicate_rows)

    stability.to_csv(
        OUTPUT_DIR / "stability_case_replicates.csv",
        index=False,
    )
    replicate_df.to_csv(
        OUTPUT_DIR / "stability_replicate_summary.csv",
        index=False,
    )

    by_fraction = summarize(
        stability,
        ["drop_fraction"],
    )
    by_fraction.to_csv(
        OUTPUT_DIR / "stability_drop_fraction_summary.csv",
        index=False,
    )

    by_outcome = summarize(
        stability,
        ["drop_fraction", "outcome"],
    )
    by_outcome.to_csv(
        OUTPUT_DIR / "stability_outcome_summary.csv",
        index=False,
    )

    by_correctness = summarize(
        stability,
        [
            "drop_fraction",
            "model_correct_reference",
        ],
    )
    by_correctness["correctness_label"] = (
        by_correctness[
            "model_correct_reference"
        ].map(
            {0: "incorrect", 1: "correct"}
        )
    )
    by_correctness.to_csv(
        OUTPUT_DIR / "stability_correctness_summary.csv",
        index=False,
    )

    per_case = summarize(
        stability,
        [
            "drop_fraction",
            "analysis_case_id",
            "outcome",
            "model_correct_reference",
            "attack_category",
        ],
    )
    per_case.to_csv(
        OUTPUT_DIR / "stability_per_case_summary.csv",
        index=False,
    )

    config = {
        "dataset": raw_path.name,
        "reference_model": str(MODEL_FILE),
        "phase1_sample": str(SAMPLE_FILE),
        "drop_fractions": args.drop_fractions,
        "replicates_per_fraction": args.replicates,
        "top_k": args.top_k,
        "secondary_top_k": args.secondary_top_k,
        "max_cases_per_outcome": (
            args.max_cases_per_outcome
        ),
        "random_seed": RANDOM_SEED,
        "reference_train_fit_rows": int(
            len(train_fit_idx)
        ),
        "perturbation_definition": (
            "For each replicate, remove a stratified random fraction "
            "of the fixed 500k reference training-fit set, retrain the same "
            "RandomForest hyperparameters with the original RF random_state, "
            "and compare predictions and SHAP explanations on the fixed "
            "Phase-1 test cases."
        ),
        "stability_metrics": {
            "prediction_same_as_reference": (
                "Whether perturbed and reference classifiers predict "
                "the same class."
            ),
            "probability_abs_change": (
                "Absolute change in attack probability."
            ),
            "top1_same": (
                "Whether the largest absolute-SHAP feature is unchanged."
            ),
            "topk_jaccard": (
                f"Jaccard overlap of top-{args.top_k} absolute-SHAP feature sets."
            ),
            "secondary_topk_jaccard": (
                f"Jaccard overlap of top-{args.secondary_top_k} absolute-SHAP feature sets."
            ),
            "spearman_abs_shap_rank": (
                "Spearman correlation between full absolute-SHAP feature rankings."
            ),
            "shap_cosine_similarity": (
                "Cosine similarity of signed SHAP attribution vectors."
            ),
            "weighted_sign_agreement": (
                "Fraction of reference absolute-SHAP magnitude whose sign "
                "is unchanged in the perturbed model."
            ),
            "topk_sign_agreement": (
                f"Fraction of reference top-{args.top_k} features whose SHAP sign is unchanged."
            ),
        },
    }

    (
        OUTPUT_DIR / "stability_analysis_config.json"
    ).write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\nOverall stability by training-data removal:")
    show = [
        "drop_fraction",
        "n",
        "prediction_same_as_reference_mean",
        "probability_abs_change_mean",
        "top1_same_mean",
        "topk_jaccard_mean",
        "secondary_topk_jaccard_mean",
        "spearman_abs_shap_rank_mean",
        "shap_cosine_similarity_mean",
        "weighted_sign_agreement_mean",
    ]
    print(
        by_fraction[show].to_string(index=False)
    )

    print("\nSaved Phase-2 outputs in outputs/.")


if __name__ == "__main__":
    main()
