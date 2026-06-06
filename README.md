# Classical FFT/SVD Baseline for Phi-OTDR/DAS Event Classification

This repository contains a reproducible classical data mining baseline for event classification on the open BJTUSensor Phi-OTDR dataset. It compares raw downsampled waterfall signals, FFT band-energy features, SVD low-rank features, and combined FFT+SVD features with k-nearest neighbor and Linear Discriminant Analysis.

The project intentionally avoids deep learning, DAS-MAE, masked autoencoding, and custom dataset creation. The goal is a clean, report-friendly baseline for a Data Mining course project.

## Main Result

Best full-data model:

| Feature set | Classifier | Accuracy | Macro F1 |
|---|---|---:|---:|
| FFT+SVD | kNN k=3 | 0.9617 | 0.9613 |

Few-shot classification also favored FFT+SVD. With only 5 labeled samples per class, FFT+SVD reached mean macro F1 `0.5729`; with 100 samples per class, it reached `0.8757`.

See [report.md](report.md) for the full write-up and figures.

## Dataset

Use the existing `Dataset/` folder from the BJTUSensor Phi-OTDR dataset repository:

https://github.com/BJTUSensor/Phi-OTDR_dataset_and_codes

Expected structure:

```text
Dataset/
  train/
    label.txt
    01_background/
    02_dig/
    03_knock/
    04_water/
    05_shake/
    06_walk/
  test/
    label.txt
    01_background/
    02_dig/
    03_knock/
    04_water/
    05_shake/
    06_walk/
```

The local split contains `12,335` training labels and `3,084` test labels. Each readable `.mat` file stores `data` as `10000 x 12`; the loader transposes this to `12 x 10000`.

This local copy has one zero-byte test file. The runner skips empty samples, writes them to `results/skipped_samples.csv`, and evaluates on the remaining `3,083` readable test samples.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

The tested environment used:

- Python 3
- NumPy
- SciPy
- scikit-learn
- pandas
- Matplotlib

## Reproduce the Experiments

Run a small smoke test first:

```bash
python3 main.py --quick
```

Run the full experiment:

```bash
python3 main.py
```

Useful options:

```bash
python3 main.py --data-dir Dataset --target-time 1000 --fft-bands 20
python3 main.py --force-cache
```

The first full run builds feature caches. Later runs reuse them unless `--force-cache` is passed.

## Project Structure

```text
data_loader.py      Load label files and .mat samples
preprocessing.py    Normalize and downsample samples
features.py         Build raw, FFT, SVD, and FFT+SVD feature caches
experiments.py      Run full-data and few-shot classifiers
plots.py            Generate report figures
main.py             Command-line entrypoint
report.md           Final experiment report with plots
requirements.txt    Python dependencies
```

Generated outputs:

```text
cache/      cached .npy feature matrices
results/    CSV metrics and skipped-sample manifest
figures/    PNG figures for the report
```

## Feature Pipeline

Each sample is processed as a `channels x time` matrix:

1. Load `.mat` key `data`.
2. Transpose from `10000 x 12` to `12 x 10000`.
3. Apply per-sample, per-channel z-score normalization.
4. Average-pool the time axis to `12 x 1000`.
5. Extract feature sets:
   - Raw: flattened `12 x 1000` signal, 12,000 features.
   - FFT: 20 temporal frequency bands per channel, 240 features.
   - SVD: normalized singular values plus cumulative energy ratios, 17 features.
   - FFT+SVD: concatenated FFT and SVD features, 257 features.

## Experiment Design

Full-data experiment:

- Train on the full training split.
- Test on the readable test split.
- Evaluate Raw, FFT, SVD, and FFT+SVD with kNN and LDA.

Few-shot experiment:

- Sample `5, 10, 25, 50, 100` labeled training examples per class.
- Repeat with five random seeds.
- Keep the same readable test set.
- Report accuracy and macro F1-score.

## Output Files

Result tables:

- `results/full_results.csv`
- `results/full_results_summary.csv`
- `results/fewshot_results.csv`
- `results/fewshot_results_summary.csv`
- `results/best_model.csv`
- `results/skipped_samples.csv`

Figures:

- `figures/figure_1_waterfalls.png`
- `figures/figure_2_fft_examples.png`
- `figures/figure_3_svd_curves.png`
- `figures/figure_4_full_results.png`
- `figures/figure_5_fewshot.png`
- `figures/figure_6_confusion_matrix.png`
- `figures/figure_7_feature_projection.png`
- `figures/figure_8_per_class_metrics.png`
- `figures/figure_9_feature_extraction_example.png`

## Key Figures

![Full-data results](figures/figure_4_full_results.png)

![Few-shot results](figures/figure_5_fewshot.png)

![Best-model confusion matrix](figures/figure_6_confusion_matrix.png)

![FFT+SVD feature projection](figures/figure_7_feature_projection.png)

![Per-class best-model metrics](figures/figure_8_per_class_metrics.png)

![Feature extraction example](figures/figure_9_feature_extraction_example.png)

## Notes

The raw flattened representation is included as a baseline, but it performs poorly compared with compact FFT features. This is useful for the report narrative: classical feature extraction can matter more than simply using many raw signal values.

SVD alone captures some low-rank structure but loses important temporal frequency information. FFT+SVD gives the best overall result, suggesting that the low-rank summary adds complementary information to the frequency-domain representation.
