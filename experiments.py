"""Classification experiments for full-data and few-shot settings."""

from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


KNN_K_VALUES = (1, 3, 5, 7)


@dataclass(frozen=True)
class BestModelResult:
    """Predictions and metadata for the best full-data model."""

    feature_set: str
    classifier: str
    accuracy: float
    macro_f1: float
    y_pred: np.ndarray
    confusion: np.ndarray


def _fit_predict(model: object, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    pipeline = make_pipeline(StandardScaler(), model)
    pipeline.fit(x_train, y_train)
    return pipeline.predict(x_test)


def _majority_vote(neighbor_labels: np.ndarray, k: int, classes: np.ndarray) -> np.ndarray:
    predictions = np.empty(neighbor_labels.shape[0], dtype=classes.dtype)
    for row_index, row in enumerate(neighbor_labels[:, :k]):
        counts = np.asarray([(row == label).sum() for label in classes])
        predictions[row_index] = classes[int(np.argmax(counts))]
    return predictions


def _knn_predictions(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> dict[str, np.ndarray]:
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    max_k = max(KNN_K_VALUES)
    neighbors = NearestNeighbors(n_neighbors=max_k, metric="euclidean", n_jobs=-1)
    neighbors.fit(x_train_scaled)
    indices = neighbors.kneighbors(x_test_scaled, return_distance=False)
    neighbor_labels = y_train[indices]
    classes = np.unique(y_train)
    return {f"knn_k{k}": _majority_vote(neighbor_labels, k=k, classes=classes) for k in KNN_K_VALUES}


def evaluate_full_data(
    train_features: dict[str, np.ndarray],
    test_features: dict[str, np.ndarray],
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple[pd.DataFrame, BestModelResult]:
    """Evaluate all feature sets and classifiers on the provided train/test split."""

    rows: list[dict[str, object]] = []
    best: BestModelResult | None = None

    for feature_set, x_train in train_features.items():
        x_test = test_features[feature_set]
        print(f"[experiments] full: {feature_set} + kNN family", flush=True)
        for classifier, y_pred in _knn_predictions(x_train, y_train, x_test).items():
            accuracy = accuracy_score(y_test, y_pred)
            macro_f1 = f1_score(y_test, y_pred, average="macro")
            rows.append(
                {
                    "experiment": "full",
                    "feature_set": feature_set,
                    "classifier": classifier,
                    "classifier_family": "kNN",
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "n_train": len(y_train),
                    "n_test": len(y_test),
                }
            )
            if best is None or macro_f1 > best.macro_f1:
                best = BestModelResult(
                    feature_set=feature_set,
                    classifier=classifier,
                    accuracy=float(accuracy),
                    macro_f1=float(macro_f1),
                    y_pred=np.asarray(y_pred),
                    confusion=confusion_matrix(y_test, y_pred, labels=np.unique(y_test)),
                )

        classifier = "lda"
        family = "LDA"
        model = LinearDiscriminantAnalysis()
        print(f"[experiments] full: {feature_set} + {classifier}", flush=True)
        y_pred = _fit_predict(model, x_train, y_train, x_test)
        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        rows.append(
            {
                "experiment": "full",
                "feature_set": feature_set,
                "classifier": classifier,
                "classifier_family": family,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "n_train": len(y_train),
                "n_test": len(y_test),
            }
        )
        if best is None or macro_f1 > best.macro_f1:
            best = BestModelResult(
                feature_set=feature_set,
                classifier=classifier,
                accuracy=float(accuracy),
                macro_f1=float(macro_f1),
                y_pred=np.asarray(y_pred),
                confusion=confusion_matrix(y_test, y_pred, labels=np.unique(y_test)),
            )

    if best is None:
        raise RuntimeError("No full-data experiments were run")
    return pd.DataFrame(rows), best


def summarize_full_results(full_results: pd.DataFrame) -> pd.DataFrame:
    """Keep the best row per feature set and classifier family."""

    sorted_results = full_results.sort_values("macro_f1", ascending=False)
    return (
        sorted_results.groupby(["feature_set", "classifier_family"], as_index=False)
        .head(1)
        .sort_values(["feature_set", "classifier_family"])
        .reset_index(drop=True)
    )


def sample_few_shot_indices(y_train: np.ndarray, shots_per_class: int, seed: int) -> np.ndarray:
    """Sample a fixed number of training examples per class."""

    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for label in np.unique(y_train):
        label_indices = np.flatnonzero(y_train == label)
        if shots_per_class > len(label_indices):
            raise ValueError(
                f"Requested {shots_per_class} shots for class {label}, "
                f"but only {len(label_indices)} samples are available"
            )
        selected.append(rng.choice(label_indices, size=shots_per_class, replace=False))
    combined = np.concatenate(selected)
    rng.shuffle(combined)
    return combined


def evaluate_few_shot(
    train_features: dict[str, np.ndarray],
    test_features: dict[str, np.ndarray],
    y_train: np.ndarray,
    y_test: np.ndarray,
    shots: tuple[int, ...] = (5, 10, 25, 50, 100),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> pd.DataFrame:
    """Run repeated few-shot experiments."""

    rows: list[dict[str, object]] = []
    for shot in shots:
        for seed in seeds:
            indices = sample_few_shot_indices(y_train, shots_per_class=shot, seed=seed)
            y_subset = y_train[indices]
            for feature_set, x_train_full in train_features.items():
                x_train = x_train_full[indices]
                x_test = test_features[feature_set]
                print(
                    f"[experiments] few-shot: shots={shot} seed={seed} "
                    f"{feature_set} + kNN family",
                    flush=True,
                )
                for classifier, y_pred in _knn_predictions(x_train, y_subset, x_test).items():
                    rows.append(
                        {
                            "experiment": "few_shot",
                            "shots_per_class": shot,
                            "seed": seed,
                            "feature_set": feature_set,
                            "classifier": classifier,
                            "classifier_family": "kNN",
                            "accuracy": accuracy_score(y_test, y_pred),
                            "macro_f1": f1_score(y_test, y_pred, average="macro"),
                            "n_train": len(indices),
                            "n_test": len(y_test),
                        }
                    )

                classifier = "lda"
                family = "LDA"
                model = LinearDiscriminantAnalysis()
                print(
                    f"[experiments] few-shot: shots={shot} seed={seed} "
                    f"{feature_set} + {classifier}",
                    flush=True,
                )
                y_pred = _fit_predict(model, x_train, y_subset, x_test)
                rows.append(
                    {
                        "experiment": "few_shot",
                        "shots_per_class": shot,
                        "seed": seed,
                        "feature_set": feature_set,
                        "classifier": classifier,
                        "classifier_family": family,
                        "accuracy": accuracy_score(y_test, y_pred),
                        "macro_f1": f1_score(y_test, y_pred, average="macro"),
                        "n_train": len(indices),
                        "n_test": len(y_test),
                    }
                )

    return pd.DataFrame(rows)


def summarize_few_shot_results(fewshot_results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate few-shot metrics over random seeds."""

    grouped = fewshot_results.groupby(
        ["shots_per_class", "feature_set", "classifier", "classifier_family"],
        as_index=False,
    )
    return grouped.agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
    )
