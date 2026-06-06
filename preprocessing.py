"""Simple preprocessing for Phi-OTDR waterfall samples."""

from __future__ import annotations

import numpy as np


def zscore_per_channel(sample: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize each spatial channel independently over time."""

    sample = np.asarray(sample, dtype=np.float32)
    mean = sample.mean(axis=1, keepdims=True)
    std = sample.std(axis=1, keepdims=True)
    return (sample - mean) / np.maximum(std, eps)


def average_pool_time(sample: np.ndarray, target_time: int = 1000) -> np.ndarray:
    """Downsample the temporal axis by non-overlapping average pooling."""

    if target_time <= 0:
        raise ValueError("target_time must be positive")

    channels, time_points = sample.shape
    if time_points == target_time:
        return sample.astype(np.float32, copy=False)
    if time_points < target_time:
        return sample.astype(np.float32, copy=False)

    window = time_points // target_time
    usable = window * target_time
    pooled = sample[:, :usable].reshape(channels, target_time, window).mean(axis=2)
    return pooled.astype(np.float32, copy=False)


def preprocess_sample(sample: np.ndarray, target_time: int = 1000) -> np.ndarray:
    """Normalize and downsample one channels x time sample."""

    normalized = zscore_per_channel(sample)
    return average_pool_time(normalized, target_time=target_time)
