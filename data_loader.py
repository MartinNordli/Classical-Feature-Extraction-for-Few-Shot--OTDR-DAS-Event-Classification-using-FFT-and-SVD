"""Dataset loading utilities for the Phi-OTDR event dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy.io as sio


CLASS_NAMES: dict[int, str] = {
    0: "background",
    1: "digging",
    2: "knocking",
    3: "watering",
    4: "shaking",
    5: "walking",
}


@dataclass(frozen=True)
class SampleRecord:
    """One labeled .mat file entry from the provided label files."""

    path: Path
    label: int


def read_label_file(data_dir: Path | str, split: str) -> list[SampleRecord]:
    """Read Dataset/{split}/label.txt into absolute sample paths and labels."""

    data_dir = Path(data_dir)
    split_dir = data_dir / split
    label_path = split_dir / "label.txt"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file: {label_path}")

    records: list[SampleRecord] = []
    with label_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                relative_path, raw_label = stripped.split()
            except ValueError as exc:
                raise ValueError(f"Malformed label line {line_no} in {label_path}: {line!r}") from exc

            sample_path = split_dir / relative_path.lstrip("/")
            label = int(raw_label)
            if label not in CLASS_NAMES:
                raise ValueError(f"Unknown label {label} on line {line_no} in {label_path}")
            if not sample_path.exists():
                raise FileNotFoundError(f"Label file references missing sample: {sample_path}")
            records.append(SampleRecord(path=sample_path, label=label))

    return records


def load_mat_sample(path: Path | str, key: str = "data") -> np.ndarray:
    """Load one .mat sample and return it as channels x time."""

    path = Path(path)
    mat = sio.loadmat(path)
    if key not in mat:
        available = ", ".join(k for k in mat if not k.startswith("__"))
        raise KeyError(f"Missing key {key!r} in {path}. Available keys: {available}")

    array = np.asarray(mat[key])
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D matrix in {path}, got shape {array.shape}")

    # The BJTUSensor files store data as time x channels, typically 10000 x 12.
    # Downstream feature code uses the report convention: channels x time.
    if array.shape[0] >= array.shape[1]:
        array = array.T
    return array


def labels_from_records(records: Iterable[SampleRecord]) -> np.ndarray:
    """Return integer labels from records."""

    return np.asarray([record.label for record in records], dtype=np.int64)


def stratified_sample_records(
    records: list[SampleRecord],
    per_class: int,
    seed: int = 0,
) -> list[SampleRecord]:
    """Sample up to per_class records per class for quick smoke tests."""

    rng = np.random.default_rng(seed)
    selected: list[SampleRecord] = []
    labels = sorted(CLASS_NAMES)
    for label in labels:
        class_records = [record for record in records if record.label == label]
        if len(class_records) <= per_class:
            selected.extend(class_records)
            continue
        indices = rng.choice(len(class_records), size=per_class, replace=False)
        selected.extend(class_records[int(index)] for index in indices)

    selected.sort(key=lambda record: (record.label, str(record.path)))
    return selected


def filter_nonempty_records(records: list[SampleRecord]) -> tuple[list[SampleRecord], list[tuple[SampleRecord, str]]]:
    """Drop zero-byte samples that cannot be read as MATLAB files."""

    valid: list[SampleRecord] = []
    skipped: list[tuple[SampleRecord, str]] = []
    for record in records:
        if record.path.stat().st_size == 0:
            skipped.append((record, "empty_file"))
        else:
            valid.append(record)
    return valid, skipped


def class_counts(records: Iterable[SampleRecord]) -> dict[int, int]:
    """Count records per integer class label."""

    counts = {label: 0 for label in CLASS_NAMES}
    for record in records:
        counts[record.label] += 1
    return counts
