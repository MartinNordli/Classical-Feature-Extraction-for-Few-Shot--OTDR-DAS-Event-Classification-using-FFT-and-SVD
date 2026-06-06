"""Report plots for the classical Phi-OTDR baseline project."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str((Path.cwd() / ".cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from data_loader import SampleRecord, load_mat_sample
from preprocessing import preprocess_sample


FEATURE_LABELS = {
    "raw": "Raw",
    "fft": "FFT",
    "svd": "SVD",
    "fft_svd": "FFT+SVD",
}


def _ensure_parent(path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_waterfalls(
    records: list[SampleRecord],
    class_names: dict[int, str],
    output_path: Path | str,
    target_time: int = 1000,
) -> None:
    """Plot one normalized waterfall example per class."""

    output_path = _ensure_parent(output_path)
    by_class: dict[int, SampleRecord] = {}
    for record in records:
        by_class.setdefault(record.label, record)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for axis, label in zip(axes.ravel(), sorted(class_names)):
        sample = preprocess_sample(load_mat_sample(by_class[label].path), target_time=target_time)
        image = axis.imshow(sample, aspect="auto", cmap="viridis", interpolation="nearest")
        axis.set_title(class_names[label])
        axis.set_xlabel("Downsampled time")
        axis.set_ylabel("Channel")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    fig.suptitle("Example Phi-OTDR waterfall samples")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_time_fft_examples(
    records: list[SampleRecord],
    class_names: dict[int, str],
    output_path: Path | str,
    target_time: int = 1000,
) -> None:
    """Plot time-domain and FFT examples for two different classes."""

    output_path = _ensure_parent(output_path)
    chosen_labels = [label for label in (0, 2) if label in class_names]
    if len(chosen_labels) < 2:
        chosen_labels = sorted(class_names)[:2]

    records_by_label = {label: next(record for record in records if record.label == label) for label in chosen_labels}
    fig, axes = plt.subplots(2, len(chosen_labels), figsize=(10, 6), constrained_layout=True)
    if axes.ndim == 1:
        axes = axes.reshape(2, 1)

    for column, label in enumerate(chosen_labels):
        sample = preprocess_sample(load_mat_sample(records_by_label[label].path), target_time=target_time)
        channel_signal = sample[sample.shape[0] // 2]
        fft_magnitude = np.abs(np.fft.rfft(channel_signal))[1:]

        axes[0, column].plot(channel_signal, linewidth=1)
        axes[0, column].set_title(f"{class_names[label]}: time signal")
        axes[0, column].set_xlabel("Downsampled time")
        axes[0, column].set_ylabel("Amplitude")

        axes[1, column].plot(fft_magnitude, linewidth=1)
        axes[1, column].set_title(f"{class_names[label]}: FFT magnitude")
        axes[1, column].set_xlabel("Frequency bin")
        axes[1, column].set_ylabel("Magnitude")

    fig.suptitle("Time-domain and frequency-domain examples")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_svd_curves(
    svd_feature_matrix: np.ndarray,
    labels: np.ndarray,
    class_names: dict[int, str],
    output_path: Path | str,
    n_singular_values: int = 12,
) -> None:
    """Plot average normalized singular value curves by class."""

    output_path = _ensure_parent(output_path)
    fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    x_values = np.arange(1, n_singular_values + 1)

    for label in sorted(class_names):
        class_rows = svd_feature_matrix[labels == label, :n_singular_values]
        if len(class_rows) == 0:
            continue
        mean_curve = np.asarray(class_rows).mean(axis=0)
        axis.plot(x_values, mean_curve, marker="o", label=class_names[label])

    axis.set_xlabel("Singular value index")
    axis.set_ylabel("Mean normalized singular value")
    axis.set_title("Average normalized singular value curves")
    axis.legend()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _fft_band_energy_matrix(sample: np.ndarray, n_bands: int) -> np.ndarray:
    spectrum = np.fft.rfft(sample, axis=1)
    power = np.abs(spectrum[:, 1:]) ** 2
    bands = np.array_split(power, n_bands, axis=1)
    return np.stack([band.mean(axis=1) for band in bands], axis=1)


def plot_feature_extraction_example(
    records: list[SampleRecord],
    class_names: dict[int, str],
    output_path: Path | str,
    target_time: int = 1000,
    fft_bands: int = 20,
) -> None:
    """Show raw, FFT, and SVD views for two representative samples."""

    output_path = _ensure_parent(output_path)
    chosen_labels = [label for label in (0, 2) if label in class_names]
    if len(chosen_labels) < 2:
        chosen_labels = sorted(class_names)[:2]
    by_label = {label: next(record for record in records if record.label == label) for label in chosen_labels}

    fig, axes = plt.subplots(len(chosen_labels), 3, figsize=(13, 6.5), constrained_layout=True)
    if axes.ndim == 1:
        axes = axes.reshape(1, -1)

    for row, label in enumerate(chosen_labels):
        sample = preprocess_sample(load_mat_sample(by_label[label].path), target_time=target_time)
        fft_bands_matrix = np.log1p(_fft_band_energy_matrix(sample, n_bands=fft_bands))
        singular_values = np.linalg.svd(sample, compute_uv=False).astype(np.float32)
        normalized_singular_values = singular_values / max(float(singular_values.sum()), 1e-12)

        raw_axis = axes[row, 0]
        raw_image = raw_axis.imshow(sample, aspect="auto", cmap="viridis", interpolation="nearest")
        raw_axis.set_title(f"{class_names[label]}: raw waterfall")
        raw_axis.set_xlabel("Downsampled time")
        raw_axis.set_ylabel("Channel")
        fig.colorbar(raw_image, ax=raw_axis, fraction=0.046, pad=0.04)

        fft_axis = axes[row, 1]
        fft_image = fft_axis.imshow(fft_bands_matrix, aspect="auto", cmap="magma", interpolation="nearest")
        fft_axis.set_title("FFT band energy")
        fft_axis.set_xlabel("Frequency band")
        fft_axis.set_ylabel("Channel")
        fig.colorbar(fft_image, ax=fft_axis, fraction=0.046, pad=0.04)

        svd_axis = axes[row, 2]
        x_values = np.arange(1, normalized_singular_values.size + 1)
        svd_axis.plot(x_values, normalized_singular_values, marker="o", linewidth=1.5)
        svd_axis.set_title("Normalized SVD values")
        svd_axis.set_xlabel("Singular value index")
        svd_axis.set_ylabel("Normalized value")
        svd_axis.set_ylim(0.0, max(0.5, float(normalized_singular_values.max()) * 1.15))
        svd_axis.grid(alpha=0.25)

    fig.suptitle("Feature extraction views for representative Phi-OTDR samples")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_full_results(full_results: pd.DataFrame, output_path: Path | str) -> None:
    """Plot full-data macro F1 for the best kNN setting and LDA."""

    output_path = _ensure_parent(output_path)
    plot_df = (
        full_results.sort_values("macro_f1", ascending=False)
        .groupby(["feature_set", "classifier_family"], as_index=False)
        .head(1)
        .copy()
    )

    feature_order = ["raw", "fft", "svd", "fft_svd"]
    family_order = ["kNN", "LDA"]
    x = np.arange(len(feature_order))
    width = 0.36

    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for offset, family in enumerate(family_order):
        values = []
        labels = []
        for feature in feature_order:
            row = plot_df[(plot_df["feature_set"] == feature) & (plot_df["classifier_family"] == family)]
            if row.empty:
                values.append(np.nan)
                labels.append("")
            else:
                values.append(float(row.iloc[0]["macro_f1"]))
                labels.append(str(row.iloc[0]["classifier"]))
        positions = x + (offset - 0.5) * width
        bars = axis.bar(positions, values, width=width, label=family)
        for bar, classifier_label in zip(bars, labels):
            if classifier_label:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    classifier_label,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=45,
                )

    axis.set_xticks(x)
    axis.set_xticklabels([FEATURE_LABELS[name] for name in feature_order])
    axis.set_ylabel("Macro F1-score")
    axis.set_ylim(0.0, 1.05)
    axis.set_title("Full-data classification results")
    axis.legend()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_fewshot_results(fewshot_results: pd.DataFrame, output_path: Path | str) -> None:
    """Plot few-shot macro F1 curves using the best classifier per feature set."""

    output_path = _ensure_parent(output_path)
    feature_order = ["raw", "fft", "svd", "fft_svd"]
    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)

    for feature in feature_order:
        feature_df = fewshot_results[fewshot_results["feature_set"] == feature]
        if feature_df.empty:
            continue
        classifier_scores = feature_df.groupby("classifier")["macro_f1"].mean()
        best_classifier = str(classifier_scores.idxmax())
        best_df = feature_df[feature_df["classifier"] == best_classifier]
        summary = (
            best_df.groupby("shots_per_class", as_index=False)
            .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"))
            .sort_values("shots_per_class")
        )
        x_values = summary["shots_per_class"].to_numpy(dtype=float)
        y_values = summary["macro_f1_mean"].to_numpy(dtype=float)
        y_std = summary["macro_f1_std"].fillna(0.0).to_numpy(dtype=float)
        axis.plot(x_values, y_values, marker="o", label=f"{FEATURE_LABELS[feature]} ({best_classifier})")
        axis.fill_between(x_values, y_values - y_std, y_values + y_std, alpha=0.15)

    axis.set_xlabel("Labeled training samples per class")
    axis.set_ylabel("Macro F1-score")
    axis.set_ylim(0.0, 1.05)
    axis.set_title("Few-shot performance")
    axis.legend()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: dict[int, str],
    output_path: Path | str,
) -> None:
    """Plot a labeled confusion matrix."""

    output_path = _ensure_parent(output_path)
    labels = [class_names[label] for label in sorted(class_names)]
    fig, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(np.arange(len(labels)))
    axis.set_yticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticklabels(labels)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Best-model confusion matrix")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            color = "white" if value > threshold else "black"
            axis.text(column, row, str(value), ha="center", va="center", color=color, fontsize=8)

    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_feature_projection(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    class_names: dict[int, str],
    output_path: Path | str,
) -> None:
    """Plot a 2D PCA projection of standardized FFT+SVD test features."""

    output_path = _ensure_parent(output_path)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    pca = PCA(n_components=2, random_state=0)
    pca.fit(x_train_scaled)
    projected = pca.transform(x_test_scaled)

    fig, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    cmap = plt.get_cmap("tab10")
    for color_index, label in enumerate(sorted(class_names)):
        mask = y_test == label
        axis.scatter(
            projected[mask, 0],
            projected[mask, 1],
            s=12,
            alpha=0.55,
            color=cmap(color_index),
            label=class_names[label],
            edgecolors="none",
        )

    explained = pca.explained_variance_ratio_ * 100
    axis.set_xlabel(f"PC1 ({explained[0]:.1f}% variance)")
    axis.set_ylabel(f"PC2 ({explained[1]:.1f}% variance)")
    axis.set_title("PCA projection of FFT+SVD test features")
    axis.legend(markerscale=1.6, fontsize=8)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: dict[int, str],
    output_path: Path | str,
) -> None:
    """Plot per-class precision, recall, and F1-score."""

    output_path = _ensure_parent(output_path)
    labels = np.asarray(sorted(class_names))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    x = np.arange(len(labels))
    width = 0.26
    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    axis.bar(x - width, precision, width=width, label="Precision")
    axis.bar(x, recall, width=width, label="Recall")
    axis.bar(x + width, f1, width=width, label="F1-score")

    axis.set_xticks(x)
    axis.set_xticklabels([class_names[int(label)] for label in labels], rotation=30, ha="right")
    axis.set_ylabel("Score")
    axis.set_ylim(0.0, 1.05)
    axis.set_title("Per-class metrics for the best full-data model")
    axis.legend()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
