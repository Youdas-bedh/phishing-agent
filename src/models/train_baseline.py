"""Train a GPU TF-IDF and logistic regression phishing baseline."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cudf
import cupy as cp
import joblib
import numpy as np
import sklearn
from cuml import __version__ as cuml_version
from cuml.feature_extraction.text import TfidfVectorizer
from cuml.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "processed"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models"
EXPECTED_COLUMNS = {"text", "label", "source"}
CANDIDATES = (
    {"C": 0.5, "class_weight": None},
    {"C": 1.0, "class_weight": None},
    {"C": 1.0, "class_weight": "balanced"},
    {"C": 2.0, "class_weight": "balanced"},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing train.csv, validation.csv and test.csv (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for the trained bundle and metrics (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--max-features", type=int, default=150_000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--max-df", type=float, default=0.995)
    parser.add_argument("--ngram-max", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--min-phishing-precision",
        type=float,
        default=0.90,
        help="Minimum validation precision required before maximizing phishing recall.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_features <= 0:
        raise ValueError("--max-features must be greater than zero.")
    if args.min_df <= 0:
        raise ValueError("--min-df must be greater than zero.")
    if not 0.0 < args.max_df <= 1.0:
        raise ValueError("--max-df must be in the interval (0, 1].")
    if not 0.0 <= args.min_phishing_precision <= 1.0:
        raise ValueError("--min-phishing-precision must be in the interval [0, 1].")


def require_gpu() -> dict[str, Any]:
    device_count = cp.cuda.runtime.getDeviceCount()
    if device_count < 1:
        raise RuntimeError("No CUDA GPU is visible. This training script is GPU-only.")

    device_id = cp.cuda.Device().id
    properties = cp.cuda.runtime.getDeviceProperties(device_id)
    raw_name = properties["name"]
    name = raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)
    total_memory = int(properties["totalGlobalMem"])
    device = {
        "id": int(device_id),
        "name": name,
        "compute_capability": f"{properties['major']}.{properties['minor']}",
        "memory_gib": round(total_memory / 1024**3, 2),
    }
    print(
        f"GPU: {device['name']} | compute capability {device['compute_capability']} | "
        f"{device['memory_gib']} GiB"
    )
    return device


def load_split(data_dir: Path, split_name: str) -> cudf.DataFrame:
    csv_path = data_dir / f"{split_name}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing dataset: {csv_path}")

    frame = cudf.read_csv(csv_path)
    missing_columns = EXPECTED_COLUMNS.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{csv_path.name} is missing columns: {missing}")

    frame = frame[["text", "label", "source"]]
    if bool(frame["label"].isnull().any()):
        raise ValueError(f"{csv_path.name} contains null labels.")

    frame["label"] = frame["label"].astype("int32")
    labels = set(frame["label"].unique().to_pandas().tolist())
    if labels != {0, 1}:
        raise ValueError(f"{csv_path.name} must contain labels 0 and 1, got {sorted(labels)}")

    frame["text"] = frame["text"].fillna("").astype("str").str.strip()
    empty_count = int((frame["text"].str.len() == 0).sum())
    if empty_count:
        raise ValueError(f"{csv_path.name} contains {empty_count} empty texts.")

    counts = frame["label"].value_counts().sort_index().to_pandas().to_dict()
    print(f"{split_name:10} rows={len(frame):6} labels={counts}")
    return frame


def probabilities_for_phishing(model: LogisticRegression, features: Any) -> np.ndarray:
    probabilities = cp.asarray(model.predict_proba(features))
    return cp.asnumpy(probabilities[:, 1]).astype(np.float64, copy=False)


def labels_to_numpy(labels: cudf.Series) -> np.ndarray:
    return cp.asnumpy(labels.to_cupy()).astype(np.int32, copy=False)


def metrics_at_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    roc_auc: float | None = None,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(np.int32)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "threshold": round(float(threshold), 4),
        "phishing_precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "phishing_recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "phishing_f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc if roc_auc is not None else roc_auc_score(labels, probabilities)),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def choose_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    minimum_precision: float,
) -> tuple[dict[str, Any], bool]:
    roc_auc = float(roc_auc_score(labels, probabilities))
    threshold_metrics = [
        metrics_at_threshold(labels, probabilities, threshold, roc_auc)
        for threshold in np.linspace(0.20, 0.80, 61)
    ]
    eligible = [
        metrics
        for metrics in threshold_metrics
        if metrics["phishing_precision"] >= minimum_precision
    ]

    if eligible:
        best = max(
            eligible,
            key=lambda item: (
                item["phishing_recall"],
                item["phishing_f1"],
                item["phishing_precision"],
                item["threshold"],
            ),
        )
        return best, True

    best = max(
        threshold_metrics,
        key=lambda item: (
            item["phishing_f1"],
            item["phishing_recall"],
            item["phishing_precision"],
        ),
    )
    return best, False


def candidate_rank(candidate: dict[str, Any]) -> tuple[float, ...]:
    metrics = candidate["validation"]
    return (
        float(candidate["meets_minimum_precision"]),
        metrics["phishing_recall"] if candidate["meets_minimum_precision"] else metrics["phishing_f1"],
        metrics["phishing_f1"],
        metrics["roc_auc"],
        metrics["phishing_precision"],
    )


def print_evaluation(title: str, labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> None:
    predictions = (probabilities >= threshold).astype(np.int32)
    print(f"\n{title} (threshold={threshold:.2f})")
    print(classification_report(labels, predictions, target_names=["legitimate", "phishing"], digits=4))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(labels, predictions, labels=[0, 1]))
    print(f"ROC-AUC: {roc_auc_score(labels, probabilities):.4f}")


def train(args: argparse.Namespace) -> None:
    validate_args(args)
    cp.random.seed(RANDOM_STATE)
    started_at = time.perf_counter()
    device = require_gpu()

    train_frame = load_split(args.data_dir, "train")
    validation_frame = load_split(args.data_dir, "validation")

    tfidf_parameters = {
        "lowercase": True,
        "ngram_range": (1, args.ngram_max),
        "min_df": args.min_df,
        "max_df": args.max_df,
        "max_features": args.max_features,
        "sublinear_tf": True,
        "norm": "l2",
        "dtype": cp.float32,
    }
    print(f"\nTF-IDF parameters: {tfidf_parameters}")
    vectorizer = TfidfVectorizer(**tfidf_parameters)
    train_features = vectorizer.fit_transform(train_frame["text"])
    validation_features = vectorizer.transform(validation_frame["text"])
    train_labels = train_frame["label"]
    validation_labels = labels_to_numpy(validation_frame["label"])
    print(f"TF-IDF matrix: {train_features.shape[0]} rows x {train_features.shape[1]} features")

    validation_results: list[dict[str, Any]] = []
    best_model: LogisticRegression | None = None
    best_result: dict[str, Any] | None = None

    for parameters in CANDIDATES:
        print(f"\nTraining candidate: {parameters}")
        model = LogisticRegression(
            penalty="l2",
            C=parameters["C"],
            class_weight=parameters["class_weight"],
            max_iter=1_000,
            tol=1e-4,
        )
        model.fit(train_features, train_labels)
        validation_probabilities = probabilities_for_phishing(model, validation_features)
        validation_metrics, meets_precision = choose_threshold(
            validation_labels,
            validation_probabilities,
            args.min_phishing_precision,
        )
        result = {
            "parameters": parameters,
            "meets_minimum_precision": meets_precision,
            "validation": validation_metrics,
        }
        validation_results.append(result)
        print(
            "Validation: "
            f"precision={validation_metrics['phishing_precision']:.4f} "
            f"recall={validation_metrics['phishing_recall']:.4f} "
            f"F1={validation_metrics['phishing_f1']:.4f} "
            f"ROC-AUC={validation_metrics['roc_auc']:.4f} "
            f"threshold={validation_metrics['threshold']:.2f}"
        )

        if best_result is None or candidate_rank(result) > candidate_rank(best_result):
            best_model = model
            best_result = result

    if best_model is None or best_result is None:
        raise RuntimeError("Model selection produced no candidate.")

    selected_threshold = float(best_result["validation"]["threshold"])
    print(f"\nSelected candidate: {best_result['parameters']}")
    print_evaluation(
        "VALIDATION",
        validation_labels,
        probabilities_for_phishing(best_model, validation_features),
        selected_threshold,
    )

    # The test set is deliberately loaded only after model and threshold selection.
    test_frame = load_split(args.data_dir, "test")
    test_features = vectorizer.transform(test_frame["text"])
    test_labels = labels_to_numpy(test_frame["label"])
    test_probabilities = probabilities_for_phishing(best_model, test_features)
    test_metrics = metrics_at_threshold(test_labels, test_probabilities, selected_threshold)
    print_evaluation("TEST", test_labels, test_probabilities, selected_threshold)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "phishing_tfidf_logreg.joblib"
    metrics_path = args.output_dir / "metrics.json"
    completed_at = datetime.now(UTC)

    serializable_tfidf_parameters = {
        **tfidf_parameters,
        "ngram_range": list(tfidf_parameters["ngram_range"]),
        "dtype": "float32",
    }
    metadata = {
        "created_at_utc": completed_at.isoformat(),
        "random_state": RANDOM_STATE,
        "model_type": "cuML TF-IDF + cuML LogisticRegression",
        "decision_threshold": selected_threshold,
        "selected_parameters": best_result["parameters"],
        "tfidf_parameters": serializable_tfidf_parameters,
        "gpu": device,
        "versions": {
            "python": platform.python_version(),
            "cuml": cuml_version,
            "cudf": cudf.__version__,
            "cupy": cp.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    bundle = {
        "vectorizer": vectorizer,
        "classifier": best_model,
        "threshold": selected_threshold,
        "metadata": metadata,
    }
    joblib.dump(bundle, model_path)

    metrics_document = {
        **metadata,
        "selection_rule": {
            "primary": f"maximize phishing recall with validation precision >= {args.min_phishing_precision}",
            "fallback": "maximize phishing F1 when no threshold meets minimum precision",
            "threshold_range": {"minimum": 0.20, "maximum": 0.80, "step": 0.01},
        },
        "dataset_rows": {
            "train": len(train_frame),
            "validation": len(validation_frame),
            "test": len(test_frame),
        },
        "validation_candidates": validation_results,
        "selected_validation_metrics": best_result["validation"],
        "test_metrics": test_metrics,
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
    }
    metrics_path.write_text(
        json.dumps(metrics_document, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print(f"\nSaved model bundle: {model_path}")
    print(f"Saved metrics:      {metrics_path}")


def main() -> None:
    try:
        train(parse_args())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
