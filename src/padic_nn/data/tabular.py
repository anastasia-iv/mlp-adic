"""Iris loading and train-only feature encoding, with no network dependency."""

import csv
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random

from padic_nn.utils.artifacts import file_sha256


@dataclass(frozen=True)
class TrainOnlyEncoder:
    minimum: list[float]
    maximum: list[float]

    @classmethod
    def fit(cls, rows):
        if not rows or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("training features must form a non-empty matrix")
        if any(not math.isfinite(value) for row in rows for value in row):
            raise ValueError("non-finite feature")
        return cls([min(column) for column in zip(*rows)], [max(column) for column in zip(*rows)])

    def normalize(self, row):
        if len(row) != len(self.minimum):
            raise ValueError("feature dimension mismatch")
        if any(not math.isfinite(value) for value in row):
            raise ValueError("non-finite feature")
        return [min(1.0, max(0.0, (value-low)/(high-low))) if high > low else 0.0
                for value, low, high in zip(row, self.minimum, self.maximum)]

    def quantize(self, row, ring):
        return [int(math.floor(value * (ring.modulus-1) + .5)) for value in self.normalize(row)]


def reverse_digits(value, ring):
    ring.require_element(value)
    result = 0
    for _ in range(ring.precision):
        result = result*ring.p + value % ring.p
        value //= ring.p
    return result


def iris_data(path, ring, seed):
    path = Path(path)
    records = [row for row in csv.reader(path.read_text().splitlines()) if row]
    if len(records) != 150 or any(len(row) != 5 for row in records):
        raise ValueError("expected the complete 150-row UCI iris.data file")
    classes = sorted({row[-1] for row in records})
    if len(classes) != 3:
        raise ValueError("Iris must contain three classes")
    features = [[float(value) for value in row[:4]] for row in records]
    labels = [classes.index(row[-1]) for row in records]
    rng = random.Random(seed)
    indices = {"train": [], "validation": [], "test": []}
    for label in range(3):
        group = [i for i, value in enumerate(labels) if value == label]
        if len(group) != 50:
            raise ValueError("Iris class must contain 50 samples")
        rng.shuffle(group)
        indices["train"].extend(group[:30])
        indices["validation"].extend(group[30:40])
        indices["test"].extend(group[40:])
    for group in indices.values():
        rng.shuffle(group)
    encoder = TrainOnlyEncoder.fit([features[i] for i in indices["train"]])
    splits = {}
    for name, group in indices.items():
        splits[name] = {"raw": [encoder.normalize(features[i]) for i in group],
                        "quantized": [encoder.quantize(features[i], ring) for i in group],
                        "labels": [labels[i] for i in group]}
    manifest = {"dataset": "UCI Iris, unchanged iris.data", "doi": "10.24432/C56C76",
                "license": "CC-BY-4.0", "file_sha256": file_sha256(path),
                "source_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
                "seed": seed, "split_row_indices": indices, "classes": classes,
                "encoder_fit_row_indices": indices["train"], "encoder": asdict(encoder),
                "p": ring.p, "L": ring.precision,
                "quantization": "round-half-up on train-minmax normalized features; clip to [0,1]",
                "duplicates": "row-disjoint splits; identical feature vectors can occur in Iris"}
    return splits, manifest
