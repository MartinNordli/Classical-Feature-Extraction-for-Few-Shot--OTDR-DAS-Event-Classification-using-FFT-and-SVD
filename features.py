"""Classical feature extraction and cache generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from data_loader import SampleRecord, labels_from_records, load_mat_sample
from preprocessing import preprocess_sample


FEATURE_NAMES = ("raw", "fft", "svd", "fft_svd")
SVD_CUMULATIVE_K = (1, 2, 3, 5, 10)


@dataclass(frozen=True)
class FeatureBundle:
    """Cached features for a split."""

    features: Mapping[str, np.ndarray]
    labels: np.ndarray
    paths: list[str]
    n_channels: int
    target_time: int
    fft_bands: int
    svd_dim: int


def raw_flatten_features(sample: np.ndarray) -> np.ndarray:
    """Flatten a normalized, downsampled waterfall sample."""

    return sample.reshape(-1).astype(np.float32, copy=False)


def fft_band_features(sample: np.ndarray, n_bands: int = 20) -> np.ndarray:
    """Compute per-channel mean power in frequency bands, excluding DC."""

    if n_bands <= 0:
        raise ValueError("n_bands must be positive")

    spectrum = np.fft.rfft(sample, axis=1)
    power = np.abs(spectrum[:, 1:]) ** 2
    bands = np.array_split(power, n_bands, axis=1)
    features = [band.mean(axis=1) if band.shape[1] else np.zeros(sample.shape[0]) for band in bands]
    return np.stack(features, axis=1).reshape(-1).astype(np.float32)


def svd_features(sample: np.ndarray, cumulative_k: tuple[int, ...] = SVD_CUMULATIVE_K) -> np.ndarray:
    """Use normalized singular values and selected cumulative energy ratios."""

    singular_values = np.linalg.svd(sample, compute_uv=False).astype(np.float32)
    sigma_sum = float(singular_values.sum())
    if sigma_sum <= 0.0:
        normalized = np.zeros_like(singular_values)
    else:
        normalized = singular_values / sigma_sum

    energy = singular_values**2
    energy_sum = float(energy.sum())
    cumulative_energy: list[float] = []
    for k in cumulative_k:
        capped_k = min(k, singular_values.size)
        value = 0.0 if energy_sum <= 0.0 else float(energy[:capped_k].sum() / energy_sum)
        cumulative_energy.append(value)

    return np.concatenate([normalized, np.asarray(cumulative_energy, dtype=np.float32)]).astype(np.float32)


def feature_dimensions(n_channels: int, target_time: int, fft_bands: int) -> dict[str, int]:
    """Return expected feature vector sizes for the configured pipeline."""

    svd_dim = n_channels + len(SVD_CUMULATIVE_K)
    return {
        "raw": n_channels * target_time,
        "fft": n_channels * fft_bands,
        "svd": svd_dim,
        "fft_svd": n_channels * fft_bands + svd_dim,
    }


def _cache_paths(cache_dir: Path, split_name: str) -> dict[str, Path]:
    return {
        "raw": cache_dir / f"{split_name}_raw.npy",
        "fft": cache_dir / f"{split_name}_fft.npy",
        "svd": cache_dir / f"{split_name}_svd.npy",
        "fft_svd": cache_dir / f"{split_name}_fft_svd.npy",
        "labels": cache_dir / f"{split_name}_labels.npy",
        "paths": cache_dir / f"{split_name}_paths.txt",
        "meta": cache_dir / f"{split_name}_meta.json",
    }


def _cache_is_valid(
    paths: Mapping[str, Path],
    records: list[SampleRecord],
    target_time: int,
    fft_bands: int,
) -> bool:
    required = [paths[name] for name in FEATURE_NAMES] + [paths["labels"], paths["paths"], paths["meta"]]
    if not all(path.exists() for path in required):
        return False

    try:
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False

    expected = {
        "n_samples": len(records),
        "target_time": target_time,
        "fft_bands": fft_bands,
        "paths": [str(record.path) for record in records],
    }
    return all(meta.get(key) == value for key, value in expected.items())


def build_or_load_features(
    records: list[SampleRecord],
    cache_dir: Path | str,
    split_name: str,
    target_time: int = 1000,
    fft_bands: int = 20,
    force: bool = False,
) -> FeatureBundle:
    """Create or load cached feature matrices for one split."""

    if not records:
        raise ValueError(f"No records provided for split {split_name!r}")

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = _cache_paths(cache_dir, split_name)

    if not force and _cache_is_valid(paths, records, target_time, fft_bands):
        return _load_cached_bundle(paths, target_time=target_time, fft_bands=fft_bands)

    first_sample = preprocess_sample(load_mat_sample(records[0].path), target_time=target_time)
    n_channels, actual_target_time = first_sample.shape
    dims = feature_dimensions(n_channels=n_channels, target_time=actual_target_time, fft_bands=fft_bands)
    n_samples = len(records)

    arrays = {
        name: np.lib.format.open_memmap(paths[name], mode="w+", dtype=np.float32, shape=(n_samples, dims[name]))
        for name in FEATURE_NAMES
    }
    labels = labels_from_records(records)

    for row_index, record in enumerate(records):
        sample = first_sample if row_index == 0 else preprocess_sample(load_mat_sample(record.path), target_time=target_time)
        if sample.shape != (n_channels, actual_target_time):
            raise ValueError(
                f"Inconsistent preprocessed shape for {record.path}: "
                f"expected {(n_channels, actual_target_time)}, got {sample.shape}"
            )

        raw = raw_flatten_features(sample)
        fft = fft_band_features(sample, n_bands=fft_bands)
        svd = svd_features(sample)
        arrays["raw"][row_index] = raw
        arrays["fft"][row_index] = fft
        arrays["svd"][row_index] = svd
        arrays["fft_svd"][row_index] = np.concatenate([fft, svd]).astype(np.float32)

        if (row_index + 1) % 500 == 0 or row_index + 1 == n_samples:
            print(f"[features] {split_name}: processed {row_index + 1}/{n_samples} samples", flush=True)

    for array in arrays.values():
        array.flush()

    np.save(paths["labels"], labels)
    paths["paths"].write_text("\n".join(str(record.path) for record in records) + "\n", encoding="utf-8")
    meta = {
        "n_samples": n_samples,
        "n_channels": n_channels,
        "target_time": actual_target_time,
        "fft_bands": fft_bands,
        "svd_dim": dims["svd"],
        "paths": [str(record.path) for record in records],
        "feature_dimensions": dims,
    }
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return _load_cached_bundle(paths, target_time=actual_target_time, fft_bands=fft_bands)


def _load_cached_bundle(paths: Mapping[str, Path], target_time: int, fft_bands: int) -> FeatureBundle:
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    features = {name: np.load(paths[name], mmap_mode="r") for name in FEATURE_NAMES}
    labels = np.load(paths["labels"])
    sample_paths = paths["paths"].read_text(encoding="utf-8").splitlines()
    return FeatureBundle(
        features=features,
        labels=labels,
        paths=sample_paths,
        n_channels=int(meta["n_channels"]),
        target_time=target_time,
        fft_bands=fft_bands,
        svd_dim=int(meta["svd_dim"]),
    )
