"""Strict CSV loader and group-aware split for the Cardiotocography extension."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .data import AngleTransform, LabeledRows, Split
from .partitions import Hospital
from .randomness import Stream, rng


FEATURES = ("LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV", "MLTV",
            "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency")
CLASS_NAMES = ("Normal", "Suspect", "Pathological")
CODES = (1, 2, 3)
PATHOLOGICAL = 3
MISSING = {"", "?", "na", "n/a", "nan", "null", "none"}
UCI_SOURCE = {
    "repository": "UCI Machine Learning Repository",
    "dataset": "Cardiotocography",
    "landing_page": "https://archive.ics.uci.edu/dataset/193/cardiotocography",
    "doi": "10.24432/C51S4N",
    "creators": ["D. Campos", "J. Bernardes"],
    "license": "CC BY 4.0",
    "published_instances": 2126,
    "published_features": 21,
    "published_missing_values": False,
    "target": "NSP",
    "coding_reference": "https://fdfi.readthedocs.io/en/latest/case_studies/flow_case_study_ctg.html",
    "workbook_grouping_reference": "https://gitlab.com/data/d/openml/46863",
}


@dataclass(frozen=True)
class CTGData:
    features: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    audit: dict


def _collapse(features, labels, keys):
    """Deduplicate exact feature vectors and merge their recording groups."""
    parent = list(range(len(labels)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    keyed, duplicate_groups = {}, {}
    for i, (vector, key) in enumerate(zip(features, keys, strict=True)):
        members = duplicate_groups.setdefault(tuple(vector), [])
        if members:
            parent[root(i)] = root(members[0])
        members.append(i)
        if key:
            parent[root(i)] = root(keyed.setdefault(key, i))

    kept, conflicts, repeats = [], 0, 0
    for members in duplicate_groups.values():
        if len(set(labels[i] for i in members)) > 1:
            conflicts += 1
        else:
            kept.append(members[0])
            repeats += len(members) - 1
    audit = {
        "duplicate_feature_groups": sum(len(rows) > 1 for rows in duplicate_groups.values()),
        "same_label_duplicate_rows_removed": repeats,
        "conflicting_feature_groups": conflicts,
        "conflicting_rows_removed": len(labels) - len(kept) - repeats,
        "retained": len(kept),
    }
    return kept, np.asarray([root(i) for i in kept]), audit


def load_ctg_csv(path: Path, *, group_column: str | None = None) -> CTGData:
    """Accept canonical UCI headers in a locally supplied UTF-8 CSV export."""
    payload = Path(path).read_bytes()
    reader = csv.reader(StringIO(payload.decode("utf-8-sig"), newline=""))
    header = next(reader, [])
    names = [name.strip().casefold() for name in header]
    if len(set(names)) != len(names) or "" in names:
        raise ValueError("CTG CSV headers must be unique and nonempty")
    required = [name.casefold() for name in (*FEATURES, "NSP")]
    if not set(required) <= set(names):
        raise ValueError("CTG CSV requires the UCI feature names and NSP")
    if group_column is None:
        group_column = next((name for name in ("patient_id", "filename") if name in names), None)
    else:
        group_column = group_column.strip().casefold()
        if group_column not in names or group_column in required:
            raise ValueError("group column must exist outside the model features and target")
    positions = [names.index(name) for name in required]
    group_index = None if group_column is None else names.index(group_column)
    vectors, labels, keys = [], [], []
    missing = dict.fromkeys((*FEATURES, "NSP"), 0)
    raw, incomplete, missing_keys = 0, 0, 0
    for line, row in enumerate(reader, start=2):
        if not any(value.strip() for value in row):
            continue
        raw += 1
        if len(row) != len(header):
            raise ValueError(f"CTG CSV row {line} does not match the header width")
        values = [row[i].strip() for i in positions]
        key = "" if group_index is None else row[group_index].strip()
        if key.casefold() in MISSING:
            key = ""
            missing_keys += int(group_index is not None)
        absent = [value.casefold() in MISSING for value in values]
        for name, bad in zip(missing, absent, strict=True):
            missing[name] += int(bad)
        if any(absent):
            incomplete += 1
            continue
        try:
            numeric = [float(value) for value in values]
        except ValueError as exc:
            raise ValueError(f"CTG CSV row {line} needs numeric features and an NSP code") from exc
        if not np.isfinite(numeric).all() or numeric[-1] not in CODES:
            raise ValueError(f"CTG CSV row {line} has a nonfinite value or an invalid NSP code")
        vectors.append(numeric[:-1])
        labels.append(int(numeric[-1]))
        keys.append(key)
    if not vectors:
        raise ValueError("CTG CSV has no complete records")
    kept, groups, audit = _collapse(vectors, labels, keys)
    labels = np.asarray(labels, dtype=int)
    audit.update(
        sha256=sha256(payload).hexdigest(), raw_records=raw, incomplete_rows_removed=incomplete,
        missing_by_field=missing, complete_records=len(labels), grouping_column=group_column,
        missing_group_keys=missing_keys, retained_groups=len(set(groups)),
        repeated_group_keys=sum(n > 1 for n in _frequencies(key for key in keys if key).values()),
        excluded_columns=[original for original, name in zip(header, names, strict=True) if name not in required],
        complete_class_counts={name: int(np.sum(labels == code)) for name, code in zip(CLASS_NAMES, CODES)},
        retained_class_counts={name: int(np.sum(labels[kept] == code)) for name, code in zip(CLASS_NAMES, CODES)},
    )
    return CTGData(np.asarray(vectors)[kept], labels[kept], groups, audit)


def _frequencies(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def split_ctg(data: CTGData, seed: int) -> Split:
    """Choose stratified, group-disjoint folds close to 70/15/15."""
    if set(data.labels) != set(CODES):
        raise ValueError("all NSP classes must remain after cleaning")
    folds = min(7, len(set(data.groups)), *(int(np.sum(data.labels == code)) for code in CODES))
    if folds < 3:
        raise ValueError("CTG requires enough groups and examples for three splits")
    random = rng(seed, Stream.SPLIT, 14)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=int(random.integers(2**32)))
    all_rows = np.arange(len(data.labels))
    parts = [valid for _, valid in splitter.split(all_rows, data.labels, data.groups)]
    totals = np.array([np.sum(data.labels == code) for code in CODES])
    candidates = []
    for i, j in combinations(range(folds), 2):
        training = np.concatenate([p for k, p in enumerate(parts) if k not in (i, j)])
        for validation, test in ((parts[i], parts[j]), (parts[j], parts[i])):
            split = Split(training, validation, test)
            counts = np.array([[np.sum(data.labels[rows] == code) for code in CODES]
                               for rows in (training, validation, test)])
            if counts.min() and _proxy_candidates(data, validation, validation) is not None:
                score = float(np.sum((counts / totals - np.array([.70, .15, .15])[:, None])**2))
                candidates.append((score, split))
    if not candidates:
        raise ValueError("no class-complete, group-disjoint split with a Pathological proxy and validation holdout")
    return min(candidates, key=lambda pair: pair[0])[1]


def _proxy_candidates(data, validation, ordered):
    pathological = ordered[data.labels[ordered] == PATHOLOGICAL]
    for pair in combinations(pathological, 2):
        picked = np.asarray(pair, dtype=int)
        evaluation = validation[~np.isin(data.groups[validation], data.groups[picked])]
        if set(data.labels[evaluation]) == set(CODES):
            return picked, evaluation
    return None


@dataclass(frozen=True)
class PreparedCTG:
    hospitals: tuple[Hospital, ...]
    proxy: LabeledRows
    validation: LabeledRows
    test_size: int
    transform: AngleTransform


def prepare_ctg(data: CTGData, split: Split, seed: int) -> PreparedCTG:
    train, validation, test = split.train, split.validation, split.test
    groups = [set(data.groups[indices]) for indices in (train, validation, test)]
    if (any(a & b for a, b in combinations(groups, 2))
            or not np.array_equal(np.sort(np.concatenate((train, validation, test))), np.arange(len(data.labels)))):
        raise ValueError("CTG split must cover eligible rows without group leakage")
    order = rng(seed, Stream.VALIDATION, 14).permutation(validation)
    selected = _proxy_candidates(data, validation, order)
    if selected is None:
        raise ValueError("CTG validation needs two Pathological proxy rows and all three evaluation classes")
    proxy, evaluation = selected
    transform = AngleTransform.fit(data.features[train])

    def rows(indices):
        return LabeledRows(indices, transform.transform(data.features[indices]), data.labels[indices])

    train_groups = rng(seed, Stream.SPLIT, 14, 1).permutation(np.unique(data.groups[train]))
    clients = [train[np.isin(data.groups[train], group)] for group in np.array_split(train_groups, 3)]
    if any(not len(indices) for indices in clients):
        raise ValueError("each simulated CTG hospital needs training records")
    return PreparedCTG(tuple(Hospital(rows(indices), len(indices) / len(train)) for indices in clients),
                       rows(proxy), rows(evaluation), len(test), transform)


def synthetic_ctg_csv() -> bytes:
    """Generate an explicitly synthetic schema fixture with known audit edge cases."""
    random = rng(14, Stream.SPLIT, 14)
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["patient_id", "FileName", *FEATURES, "CLASS", "SUSP", "NSP"])
    rows = []
    for group in range(45):
        code = CODES[group % 3]
        center = random.normal(code * .4, 1, len(FEATURES))
        for segment in range(3):
            values = np.round(center + random.normal(0, .45, len(FEATURES)), 7).tolist()
            rows.append([f"synthetic-{group}", f"example-{group}-{segment}", *values, code + 1, int(code == 2), code])
    repeat = ["synthetic-9", "duplicate", *rows[0][2:]]
    conflict = ["synthetic-2", "label-conflict", *rows[1][2:-1], 3]
    incomplete = ["synthetic-missing", "incomplete", "", *rows[3][3:]]
    writer.writerows([*rows, repeat, conflict, incomplete])
    return buffer.getvalue().encode("utf-8")
