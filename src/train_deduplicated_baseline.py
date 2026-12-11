from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from config import RAW_DATA_DIR, MODELS_DIR, OUTPUT_DIR, RANDOM_SEED


TARGET = "Label"
ATTACK_META = "Attack"

EXCLUDED_MODEL_COLUMNS = {
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    TARGET,
    ATTACK_META,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the NF-UNSW-NB15-v2 binary baseline after removing exact "
            "duplicate model-input feature vectors."
        )
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=500_000,
        help=(
            "Maximum number of deduplicated training rows used for fitting. "
            "Use 0 for the complete training partition."
        ),
    )
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=20)
    return parser.parse_args()


def find_csv() -> Path:
    csvs = sorted(RAW_DATA_DIR.glob("*.csv"))
    if len(csvs) != 1:
        raise RuntimeError(
            f"Expected exactly one CSV in {RAW_DATA_DIR}; found {len(csvs)}."
        )
    return csvs[0]


def binary_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "false_positive_rate": float(fp / (fp + tn)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def per_attack_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for attack, group in predictions.groupby(
        "attack_category", observed=True
    ):
        true_label = int(group["true_label"].iloc[0])

        if true_label == 0:
            metric = "false_positive_rate"
            rate = float((group["predicted_label"] == 1).mean())
        else:
            metric = "detection_rate"
            rate = float((group["predicted_label"] == 1).mean())

        rows.append(
            {
                "attack_category": attack,
                "true_label": true_label,
                "n": int(len(group)),
                "metric": metric,
                "rate": rate,
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["true_label", "n"], ascending=[True, False]
    )


def deduplicate_by_model_inputs(
    X: pd.DataFrame,
    y: np.ndarray,
    attack_codes: np.ndarray,
):
    """
    Return one representative row for each exact model-input feature vector.
    """
    print("Hashing exact model-input feature vectors ...")
    hashes = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy(dtype=np.uint64)

    order = np.argsort(hashes, kind="mergesort")
    sorted_hashes = hashes[order]

    starts = np.r_[0, np.flatnonzero(
        sorted_hashes[1:] != sorted_hashes[:-1]
    ) + 1]
    ends = np.r_[starts[1:], len(order)]

    sorted_y = y[order]
    group_min_y = np.minimum.reduceat(sorted_y, starts)
    group_max_y = np.maximum.reduceat(sorted_y, starts)
    conflicting_label_groups = int(
        np.sum(group_min_y != group_max_y)
    )

    sorted_attack = attack_codes[order]
    group_min_attack = np.minimum.reduceat(sorted_attack, starts)
    group_max_attack = np.maximum.reduceat(sorted_attack, starts)
    conflicting_attack_groups = int(
        np.sum(group_min_attack != group_max_attack)
    )

    if conflicting_label_groups:
        raise RuntimeError(
            f"Found {conflicting_label_groups:,} exact model-input groups "
            "with conflicting binary labels. Deduplication has been stopped "
            "so those cases can be investigated."
        )

    representative_idx = order[starts]
    group_sizes = ends - starts

    stats = {
        "original_rows": int(len(X)),
        "unique_model_input_rows": int(len(representative_idx)),
        "duplicate_rows_removed": int(
            len(X) - len(representative_idx)
        ),
        "duplicate_row_rate": float(
            1.0 - len(representative_idx) / len(X)
        ),
        "groups_with_binary_label_conflict": conflicting_label_groups,
        "groups_with_attack_category_conflict": conflicting_attack_groups,
        "largest_duplicate_group": int(group_sizes.max()),
        "groups_with_duplicates": int(np.sum(group_sizes > 1)),
    }

    return representative_idx, stats


def split_indices(y):
    idx = np.arange(len(y), dtype=np.int64)

    train_idx, temp_idx = train_test_split(
        idx,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=y[temp_idx],
        random_state=RANDOM_SEED,
    )

    return train_idx, val_idx, test_idx


def cap_training_rows(train_idx, y, max_rows):
    if max_rows <= 0 or len(train_idx) <= max_rows:
        return train_idx

    fit_idx, _ = train_test_split(
        train_idx,
        train_size=max_rows,
        stratify=y[train_idx],
        random_state=RANDOM_SEED,
    )
    return np.sort(fit_idx)


def main():
    args = parse_args()
    csv_path = find_csv()

    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    feature_columns = [
        c for c in header if c not in EXCLUDED_MODEL_COLUMNS
    ]

    dtype_map = {c: "float32" for c in feature_columns}
    dtype_map[TARGET] = "uint8"
    dtype_map[ATTACK_META] = "category"

    print("Reading dataset ...")
    df = pd.read_csv(
        csv_path,
        usecols=feature_columns + [TARGET, ATTACK_META],
        dtype=dtype_map,
        low_memory=False,
    )

    X_full = df[feature_columns]
    y_full = df[TARGET].to_numpy(dtype=np.uint8)
    attack_cat = df[ATTACK_META].astype("category")
    attack_codes = attack_cat.cat.codes.to_numpy()
    attack_names = attack_cat.astype(str).to_numpy()

    representative_idx, dedup_stats = deduplicate_by_model_inputs(
        X_full, y_full, attack_codes
    )

    print("\nDeduplication summary:")
    for key, value in dedup_stats.items():
        print(f"  {key}: {value}")

    # Keep one representative per exact feature vector.
    X = X_full.iloc[representative_idx].reset_index(drop=True)
    y = y_full[representative_idx]
    attacks = attack_names[representative_idx]

    before = pd.Series(y_full).value_counts().sort_index()
    after = pd.Series(y).value_counts().sort_index()

    balance = pd.DataFrame(
        [
            {
                "dataset": "original",
                "rows": len(y_full),
                "benign": int(before.get(0, 0)),
                "attack": int(before.get(1, 0)),
                "attack_rate": float(
                    before.get(1, 0) / len(y_full)
                ),
            },
            {
                "dataset": "deduplicated",
                "rows": len(y),
                "benign": int(after.get(0, 0)),
                "attack": int(after.get(1, 0)),
                "attack_rate": float(
                    after.get(1, 0) / len(y)
                ),
            },
        ]
    )
    balance.to_csv(
        OUTPUT_DIR / "dedup_class_balance.csv", index=False
    )

    train_idx, val_idx, test_idx = split_indices(y)
    fit_idx = cap_training_rows(
        train_idx, y, args.max_train_rows
    )

    split_rows = []
    for name, idx in (
        ("train_pool", train_idx),
        ("train_fit", fit_idx),
        ("validation", val_idx),
        ("test", test_idx),
    ):
        attack_n = int(y[idx].sum())
        split_rows.append(
            {
                "split": name,
                "rows": int(len(idx)),
                "benign": int(len(idx) - attack_n),
                "attack": attack_n,
                "attack_rate": float(attack_n / len(idx)),
            }
        )

    pd.DataFrame(split_rows).to_csv(
        OUTPUT_DIR / "dedup_split_summary.csv",
        index=False,
    )

    max_depth = None if args.max_depth == 0 else args.max_depth

    model = RandomForestClassifier(
        n_estimators=args.trees,
        max_depth=max_depth,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=1,
    )

    print(
        f"\nTraining on {len(fit_idx):,} deduplicated rows ..."
    )
    start = time.perf_counter()
    model.fit(X.iloc[fit_idx], y[fit_idx])
    train_seconds = time.perf_counter() - start

    metric_rows = []
    prediction_frames = []

    for split_name, idx in (
        ("validation", val_idx),
        ("test", test_idx),
    ):
        prob = model.predict_proba(X.iloc[idx])[:, 1]
        pred = (prob >= 0.5).astype(np.uint8)

        result = binary_metrics(y[idx], pred, prob)
        result["split"] = split_name
        result["threshold"] = 0.5
        result["training_seconds"] = train_seconds
        metric_rows.append(result)

        prediction_frames.append(
            pd.DataFrame(
                {
                    "dedup_row_id": idx,
                    "split": split_name,
                    "true_label": y[idx],
                    "attack_category": attacks[idx],
                    "predicted_label": pred,
                    "attack_probability": prob.astype("float32"),
                    "correct": (pred == y[idx]).astype("uint8"),
                }
            )
        )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(
        OUTPUT_DIR / "dedup_model_metrics.csv",
        index=False,
    )

    predictions_df = pd.concat(
        prediction_frames, ignore_index=True
    )
    predictions_df.to_csv(
        OUTPUT_DIR / "dedup_model_predictions.csv",
        index=False,
    )

    test_pred = predictions_df[
        predictions_df["split"] == "test"
    ]
    per_attack_summary(test_pred).to_csv(
        OUTPUT_DIR / "dedup_per_attack_performance.csv",
        index=False,
    )

    importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    importance.to_csv(
        OUTPUT_DIR / "dedup_feature_importance.csv",
        index=False,
    )

    # Since each retained feature vector is unique before splitting, exact overlap between partitions is
    # zero by construction.
    overlap_confirmation = pd.DataFrame(
        [
            {
                "deduplicated_before_split": True,
                "train_test_exact_model_input_overlap": 0,
                "validation_test_exact_model_input_overlap": 0,
            }
        ]
    )
    overlap_confirmation.to_csv(
        OUTPUT_DIR / "dedup_overlap_confirmation.csv",
        index=False,
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "target": TARGET,
            "excluded_model_columns": sorted(
                EXCLUDED_MODEL_COLUMNS
            ),
            "random_seed": RANDOM_SEED,
            "threshold": 0.5,
            "deduplicated_by_model_inputs": True,
            "representative_original_indices": representative_idx,
        },
        MODELS_DIR / "dedup_random_forest.joblib",
        compress=3,
    )

    np.savez_compressed(
        OUTPUT_DIR / "dedup_split_indices.npz",
        train_pool_idx=train_idx,
        train_fit_idx=fit_idx,
        validation_idx=val_idx,
        test_idx=test_idx,
        representative_original_indices=representative_idx,
    )

    run_config = {
        "dataset": csv_path.name,
        "original_rows": int(len(y_full)),
        "deduplicated_rows": int(len(y)),
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "excluded_model_columns": sorted(
            EXCLUDED_MODEL_COLUMNS
        ),
        "random_seed": RANDOM_SEED,
        "train_pool_fraction": 0.70,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
        "max_train_rows": args.max_train_rows,
        "trees": args.trees,
        "max_depth": max_depth,
        "min_samples_leaf": 2,
        "class_weight": "balanced_subsample",
        "decision_threshold": 0.5,
        "training_seconds": train_seconds,
        "deduplication_stats": dedup_stats,
    }

    (
        OUTPUT_DIR / "dedup_baseline_run_config.json"
    ).write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8",
    )

    print("\nClass balance:")
    print(balance.to_string(index=False))

    print("\nMetrics:")
    show = [
        "split",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "false_positive_rate",
        "balanced_accuracy",
    ]
    print(metrics_df[show].to_string(index=False))

    print("\nTop 10 features:")
    print(importance.head(10).to_string(index=False))

    print("\nSaved deduplicated-baseline outputs in outputs/ "
          "and models/dedup_random_forest.joblib")


if __name__ == "__main__":
    main()
