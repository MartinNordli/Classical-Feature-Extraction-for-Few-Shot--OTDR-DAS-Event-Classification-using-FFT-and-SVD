"""Run the classical FFT/SVD Phi-OTDR event classification baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_loader import CLASS_NAMES, class_counts, filter_nonempty_records, read_label_file, stratified_sample_records
from experiments import (
    evaluate_few_shot,
    evaluate_full_data,
    summarize_few_shot_results,
    summarize_full_results,
)
from features import FEATURE_NAMES, build_or_load_features
from plots import (
    plot_confusion_matrix,
    plot_feature_extraction_example,
    plot_feature_projection,
    plot_fewshot_results,
    plot_full_results,
    plot_per_class_metrics,
    plot_svd_curves,
    plot_time_fft_examples,
    plot_waterfalls,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Dataset"), help="Path to the dataset root.")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"), help="Directory for cached .npy features.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Directory for CSV outputs.")
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"), help="Directory for report figures.")
    parser.add_argument("--target-time", type=int, default=1000, help="Downsampled time length.")
    parser.add_argument("--fft-bands", type=int, default=20, help="Number of FFT bands per channel.")
    parser.add_argument("--force-cache", action="store_true", help="Recompute feature caches.")
    parser.add_argument("--quick", action="store_true", help="Run a small smoke test subset.")
    return parser.parse_args()


def _prepare_output_dirs(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    cache_dir = args.cache_dir
    results_dir = args.results_dir
    figures_dir = args.figures_dir
    if args.quick:
        cache_dir = cache_dir / "quick"
        results_dir = results_dir / "quick"
        figures_dir = figures_dir / "quick"
    for path in (cache_dir, results_dir, figures_dir):
        path.mkdir(parents=True, exist_ok=True)
    return cache_dir, results_dir, figures_dir


def _print_counts(name: str, counts: dict[int, int]) -> None:
    summary = ", ".join(f"{CLASS_NAMES[label]}={counts[label]}" for label in sorted(CLASS_NAMES))
    print(f"[main] {name}: {summary}", flush=True)


def _write_skipped_samples(
    skipped_by_split: list[tuple[str, object, str]],
    results_dir: Path,
) -> None:
    if not skipped_by_split:
        return
    rows = [
        {
            "split": split,
            "path": str(record.path),
            "label": record.label,
            "class_name": CLASS_NAMES[record.label],
            "reason": reason,
        }
        for split, record, reason in skipped_by_split
    ]
    output_path = results_dir / "skipped_samples.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"[main] skipped {len(rows)} unreadable sample(s); see {output_path}", flush=True)


def main() -> None:
    args = parse_args()
    cache_dir, results_dir, figures_dir = _prepare_output_dirs(args)

    train_records = read_label_file(args.data_dir, "train")
    test_records = read_label_file(args.data_dir, "test")
    _print_counts("train", class_counts(train_records))
    _print_counts("test", class_counts(test_records))

    if not args.quick:
        if len(train_records) != 12335 or len(test_records) != 3084:
            raise ValueError(
                f"Unexpected dataset sizes: train={len(train_records)}, test={len(test_records)}. "
                "Check Dataset/readme.txt and label files."
            )
    skipped_rows: list[tuple[str, object, str]] = []
    train_records, skipped_train = filter_nonempty_records(train_records)
    test_records, skipped_test = filter_nonempty_records(test_records)
    skipped_rows.extend(("train", record, reason) for record, reason in skipped_train)
    skipped_rows.extend(("test", record, reason) for record, reason in skipped_test)
    _write_skipped_samples(skipped_rows, results_dir)

    if args.quick:
        train_records = stratified_sample_records(train_records, per_class=40, seed=0)
        test_records = stratified_sample_records(test_records, per_class=25, seed=1)
        print(
            f"[main] quick mode: using {len(train_records)} train and {len(test_records)} test samples",
            flush=True,
        )

    train_bundle = build_or_load_features(
        train_records,
        cache_dir=cache_dir,
        split_name="train",
        target_time=args.target_time,
        fft_bands=args.fft_bands,
        force=args.force_cache,
    )
    test_bundle = build_or_load_features(
        test_records,
        cache_dir=cache_dir,
        split_name="test",
        target_time=args.target_time,
        fft_bands=args.fft_bands,
        force=args.force_cache,
    )

    dimensions = {name: train_bundle.features[name].shape[1] for name in FEATURE_NAMES}
    print(f"[main] feature dimensions: {dimensions}", flush=True)
    if dimensions["raw"] != train_bundle.n_channels * train_bundle.target_time:
        raise ValueError("Raw feature dimension validation failed")
    if dimensions["fft"] != train_bundle.n_channels * args.fft_bands:
        raise ValueError("FFT feature dimension validation failed")
    if dimensions["fft_svd"] != dimensions["fft"] + dimensions["svd"]:
        raise ValueError("Combined feature dimension validation failed")

    train_features = dict(train_bundle.features)
    test_features = dict(test_bundle.features)

    full_results, best_model = evaluate_full_data(
        train_features=train_features,
        test_features=test_features,
        y_train=train_bundle.labels,
        y_test=test_bundle.labels,
    )
    full_results_path = results_dir / "full_results.csv"
    full_summary_path = results_dir / "full_results_summary.csv"
    full_results.to_csv(full_results_path, index=False)
    summarize_full_results(full_results).to_csv(full_summary_path, index=False)

    shots = (5, 10, 25) if args.quick else (5, 10, 25, 50, 100)
    seeds = (0, 1) if args.quick else (0, 1, 2, 3, 4)
    fewshot_results = evaluate_few_shot(
        train_features=train_features,
        test_features=test_features,
        y_train=train_bundle.labels,
        y_test=test_bundle.labels,
        shots=shots,
        seeds=seeds,
    )
    fewshot_results_path = results_dir / "fewshot_results.csv"
    fewshot_summary_path = results_dir / "fewshot_results_summary.csv"
    fewshot_results.to_csv(fewshot_results_path, index=False)
    summarize_few_shot_results(fewshot_results).to_csv(fewshot_summary_path, index=False)

    pd.DataFrame(
        [
            {
                "feature_set": best_model.feature_set,
                "classifier": best_model.classifier,
                "accuracy": best_model.accuracy,
                "macro_f1": best_model.macro_f1,
            }
        ]
    ).to_csv(results_dir / "best_model.csv", index=False)

    plot_waterfalls(train_records, CLASS_NAMES, figures_dir / "figure_1_waterfalls.png", target_time=args.target_time)
    plot_time_fft_examples(
        train_records,
        CLASS_NAMES,
        figures_dir / "figure_2_fft_examples.png",
        target_time=args.target_time,
    )
    plot_svd_curves(
        train_bundle.features["svd"],
        train_bundle.labels,
        CLASS_NAMES,
        figures_dir / "figure_3_svd_curves.png",
        n_singular_values=train_bundle.n_channels,
    )
    plot_feature_extraction_example(
        train_records,
        CLASS_NAMES,
        figures_dir / "figure_9_feature_extraction_example.png",
        target_time=args.target_time,
        fft_bands=args.fft_bands,
    )
    plot_full_results(full_results, figures_dir / "figure_4_full_results.png")
    plot_fewshot_results(fewshot_results, figures_dir / "figure_5_fewshot.png")
    plot_confusion_matrix(best_model.confusion, CLASS_NAMES, figures_dir / "figure_6_confusion_matrix.png")
    plot_feature_projection(
        train_bundle.features["fft_svd"],
        test_bundle.features["fft_svd"],
        test_bundle.labels,
        CLASS_NAMES,
        figures_dir / "figure_7_feature_projection.png",
    )
    plot_per_class_metrics(
        test_bundle.labels,
        best_model.y_pred,
        CLASS_NAMES,
        figures_dir / "figure_8_per_class_metrics.png",
    )

    print(f"[main] saved full results: {full_results_path}", flush=True)
    print(f"[main] saved few-shot results: {fewshot_results_path}", flush=True)
    print(f"[main] saved figures: {figures_dir}", flush=True)
    print(
        "[main] best model: "
        f"{best_model.feature_set} + {best_model.classifier}, "
        f"accuracy={best_model.accuracy:.4f}, macro_f1={best_model.macro_f1:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
