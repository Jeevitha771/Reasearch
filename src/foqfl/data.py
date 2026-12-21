"""Centralized WDBC preprocessing for the simulated federation."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .randomness import Stream, rng


@dataclass(frozen=True)
class WDBC:
    features: np.ndarray
    labels: np.ndarray
    eligible: np.ndarray
    audit: dict


def audit_duplicates(features, labels, ids=None) -> tuple[np.ndarray, dict]:
    """Link records transitively by ID or exact features before splitting."""
    n = len(labels)
    if len(features) != n or (ids is not None and len(ids) != n):
        raise ValueError("features, labels and optional IDs must align")
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(keys):
        first = {}
        repeated = set()
        for i, key in enumerate(keys):
            if key is None or key == "" or (isinstance(key, (float, np.floating)) and np.isnan(key)):
                continue
            if key in first:
                repeated.add(key)
                parent[root(i)] = root(first[key])
            else:
                first[key] = i
        return len(repeated)

    id_groups = link(ids) if ids is not None else None
    feature_groups = link(map(tuple, features))
    groups = defaultdict(list)
    for i in range(n):
        groups[root(i)].append(i)

    keep, repeats, conflicts = [], [], []
    for members in groups.values():
        if len({labels[i] for i in members}) > 1:
            conflicts.append(members)
        else:
            keep.append(members[0])
            repeats.extend(members[1:])
    return np.asarray(keep, dtype=int), {
        "duplicate_id_groups": id_groups,
        "duplicate_feature_groups": feature_groups,
        "excluded_repeats": repeats,
        "excluded_conflicting_groups": conflicts,
        "retained": len(keep),
    }


def load_wdbc() -> WDBC:
    source = load_breast_cancer()
    x, raw = source.data, source.target
    names = list(map(str, source.target_names))
    counts = [int(np.count_nonzero(raw == k)) for k in (0, 1)]
    if (names != ["malignant", "benign"] or counts != [212, 357]
            or raw.shape != (569,) or x.shape != (569, 30) or not np.isfinite(x).all()):
        raise ValueError("unexpected WDBC schema, label order, class counts or nonfinite features")
    y = np.where(raw == 0, 1, -1).astype(np.int8)
    eligible, audit = audit_duplicates(x, y, source.get("ids", source.get("id")))
    audit.update(raw_records=len(raw), raw_counts=dict(zip(names, counts)), raw_to_signed=[1, -1])
    return WDBC(x, y, eligible, audit)


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def split_wdbc(data: WDBC, seed: int) -> Split:
    """Shuffle within each class, then shuffle each split. Keep original row indices."""
    random = rng(seed, Stream.SPLIT, 0)
    parts = [[], [], []]
    for label in (1, -1):
        rows = random.permutation(data.eligible[data.labels[data.eligible] == label])
        n_train = round(0.70 * len(rows))
        n_val = (len(rows) - n_train) // 2
        if not n_val:
            raise ValueError("too few cases for a stratified three-way split")
        for part, group in zip(parts, np.split(rows, [n_train, n_train + n_val])):
            part.append(group)
    return Split(*(random.permutation(np.concatenate(part)) for part in parts))


@dataclass(frozen=True)
class AngleTransform:
    scaler: StandardScaler
    pca: PCA
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def fit(cls, training: np.ndarray) -> "AngleTransform":
        scaler = StandardScaler().fit(training)
        scaled = scaler.transform(training)
        # The variance ratio is undefined for an entirely constant matrix.
        with np.errstate(invalid="ignore"):
            pca = PCA(n_components=4, svd_solver="full").fit(scaled)
        projected = pca.transform(scaled)
        return cls(scaler, pca, projected.min(axis=0), projected.max(axis=0))

    @property
    def active(self):
        # Suppress numerical noise from null components of rank-deficient input.
        tolerance = np.finfo(float).eps * max(self.pca.n_features_in_, self.pca.n_samples_)
        return self.pca.singular_values_ > tolerance * self.pca.singular_values_[0]

    def transform(self, features: np.ndarray) -> np.ndarray:
        projected = self.pca.transform(self.scaler.transform(features))
        span = self.high - self.low
        fraction = np.full_like(projected, 0.5)
        np.divide(projected - self.low, span, out=fraction, where=self.active & (span > 0))
        return np.clip((2 * fraction - 1) * np.pi, -np.pi, np.pi)

    def metadata(self) -> dict:
        return {
            "fit_split": "train",
            "n_fit": int(self.pca.n_samples_),
            "standard_mean": self.scaler.mean_.tolist(),
            "standard_scale": self.scaler.scale_.tolist(),
            "pca_mean": self.pca.mean_.tolist(),
            "pca_components": self.pca.components_.tolist(),
            "pca_solver": self.pca.svd_solver,
            "training_min": self.low.tolist(),
            "training_max": self.high.tolist(),
            "active": self.active.tolist(),
            "angle_range": [-np.pi, np.pi],
            "clip": True,
        }


@dataclass(frozen=True)
class LabeledRows:
    indices: np.ndarray
    angles: np.ndarray
    labels: np.ndarray

    def take(self, positions) -> "LabeledRows":
        return LabeledRows(self.indices[positions], self.angles[positions], self.labels[positions])


@dataclass(frozen=True)
class PreparedData:
    train: LabeledRows
    validation: LabeledRows
    test_indices: np.ndarray
    transform: AngleTransform

    def validation_subset(self, seed: int, size: int, *, malignant_only=False, draw=0,
                          replicate: int | None = None) -> LabeledRows:
        """Draw without replacement from the proxy, optionally restricting to malignant."""
        pool = self.validation
        positive = np.flatnonzero(pool.labels == 1)
        negative = np.flatnonzero(pool.labels == -1)
        capacity = len(positive) if malignant_only else len(pool.labels)
        if type(size) is not int or not 1 <= size <= capacity:
            raise ValueError(f"validation subset size must be between 1 and {capacity}")
        address = () if replicate is None else (replicate,)
        random = rng(seed, Stream.VALIDATION, 0, int(malignant_only), draw, *address)
        if malignant_only:
            return pool.take(random.choice(positive, size, replace=False))
        k = round(size * len(positive) / capacity)
        if size >= 2 and len(positive) and len(negative):
            k = min(size - 1, max(1, k))
        chosen = np.concatenate([random.choice(positive, k, replace=False),
                                 random.choice(negative, size - k, replace=False)])
        return pool.take(random.permutation(chosen))


def preprocess(data: WDBC, split: Split) -> PreparedData:
    """Fit centrally on training rows only. Never transform the sealed test set."""
    all_indices = np.concatenate([split.train, split.validation, split.test])
    if not np.array_equal(np.sort(all_indices), np.sort(data.eligible)):
        raise ValueError("split must cover eligible rows exactly once")
    transform = AngleTransform.fit(data.features[split.train])

    def rows(indices):
        return LabeledRows(indices, transform.transform(data.features[indices]), data.labels[indices])

    return PreparedData(rows(split.train), rows(split.validation), split.test, transform)
