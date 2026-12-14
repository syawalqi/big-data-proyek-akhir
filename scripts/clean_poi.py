#!/usr/bin/env python3
"""Cleaning pipeline for the POI training table.

Implements scripts/CLEANING_SPEC.md (v1, 2026-09-26) exactly.

  data/poi_full.csv  ->  data/training/{train,val,test}.csv
                         data/training/cleaning_report.txt

Standard library only. Deterministic and idempotent: re-running overwrites
the outputs with byte-identical content.

Usage (from the project root):

    python3 scripts/clean_poi.py
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import random
import re
import sys
import traceback
from collections import Counter, defaultdict
from typing import NamedTuple

# --------------------------------------------------------------------------
# Configuration (frozen by the spec)
# --------------------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "poi_full.csv")
OUT_DIR = os.path.join(ROOT, "data", "training")

DIST_THRESHOLD_M = 75.0   # two rows are duplicates at <= 75 m
CELL_DEG = 0.002         # ~222 m grid cell
MIN_CLASS_ROWS = 200     # keep only classes with >= 200 rows
SEED = 42                # the one and only source of randomness

# Neighbour cell offsets. Together with the cell itself these cover every
# possible pair (|di| <= 1 and |dj| <= 1, since 75 m < 0.002 deg) exactly
# once: the four offsets pick one representative of each +/- vector pair,
# so no pair is examined twice.
NEIGHBOUR_OFFSETS = ((1, 0), (0, 1), (1, 1), (-1, 1))

METRES_PER_DEG = 111320.0

SOURCE_COLUMNS = ["osm_type", "osm_id", "name", "key", "value", "lat", "lon"]
OUTPUT_COLUMNS = ["name", "label", "key", "value", "osm_type", "osm_id", "lat", "lon"]

_WHITESPACE = re.compile(r"\s+")


class Row(NamedTuple):
    """One cleaned POI record."""

    osm_type: str
    osm_id: int
    name: str          # whitespace-collapsed, stripped
    key: str
    value: str
    lat: float
    lon: float


# --------------------------------------------------------------------------
# Union-find (disjoint set)
# --------------------------------------------------------------------------


class UnionFind:
    __slots__ = ("parent", "size")

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        # path compression
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # union by size keeps the trees flat
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


# --------------------------------------------------------------------------
# Distance
# --------------------------------------------------------------------------


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Equirectangular approximation, per the spec."""
    dlat = (lat1 - lat2) * METRES_PER_DEG
    mid_lat = (lat1 + lat2) / 2.0
    dlon = (lon1 - lon2) * METRES_PER_DEG * math.cos(math.radians(mid_lat))
    return math.hypot(dlat, dlon)


# --------------------------------------------------------------------------
# Step 1 + 2 -- load, normalize, split named vs nameless
# --------------------------------------------------------------------------


def load_rows(path: str) -> tuple[list[Row], int, int]:
    """Return (named rows, nameless count, total data rows read)."""
    named: list[Row] = []
    nameless = 0
    total = 0

    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header != SOURCE_COLUMNS:
            raise ValueError(f"unexpected header in {path}: {header!r}")

        for lineno, record in enumerate(reader, start=2):
            if not record:
                continue
            if len(record) != len(SOURCE_COLUMNS):
                raise ValueError(
                    f"{path}:{lineno}: expected {len(SOURCE_COLUMNS)} fields, "
                    f"got {len(record)}"
                )
            total += 1
            osm_type, osm_id_raw, name, key, value, lat_raw, lon_raw = record

            name_clean = _WHITESPACE.sub(" ", name).strip()
            if not name_clean:
                nameless += 1
                continue

            try:
                named.append(
                    Row(
                        osm_type=osm_type,
                        osm_id=int(osm_id_raw),
                        name=name_clean,
                        key=key,
                        value=value,
                        lat=float(lat_raw),
                        lon=float(lon_raw),
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: bad numeric field: {exc}") from exc

    return named, nameless, total


# --------------------------------------------------------------------------
# Step 3 -- dedup
# --------------------------------------------------------------------------


def dedup(rows: list[Row]) -> tuple[list[int], int, int, int]:
    """Cluster near-duplicate rows and pick one survivor per cluster.

    Returns (survivor indices, candidate pairs, clusters, rows removed).
    """
    n = len(rows)
    uf = UnionFind(n)
    candidate_pairs = 0

    # bucket by (name.lower(), key, value, cell_lat, cell_lon)
    # math.floor matters here: the extract spans the southern hemisphere.
    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        cell_lat = math.floor(row.lat / CELL_DEG)
        cell_lon = math.floor(row.lon / CELL_DEG)
        buckets[(row.name.lower(), row.key, row.value, cell_lat, cell_lon)].append(i)

    for (dup_name, key, value, cell_lat, cell_lon), here in sorted(buckets.items()):
        # pairs inside this cell
        for a in range(len(here)):
            ia = here[a]
            row_a = rows[ia]
            for b in range(a + 1, len(here)):
                ib = here[b]
                row_b = rows[ib]
                if (
                    distance_m(row_a.lat, row_a.lon, row_b.lat, row_b.lon)
                    <= DIST_THRESHOLD_M
                ):
                    candidate_pairs += 1
                    uf.union(ia, ib)

        # pairs against neighbour cells
        for d_lat, d_lon in NEIGHBOUR_OFFSETS:
            there = buckets.get(
                (dup_name, key, value, cell_lat + d_lat, cell_lon + d_lon)
            )
            if not there:
                continue
            for ia in here:
                row_a = rows[ia]
                for ib in there:
                    row_b = rows[ib]
                    if (
                        distance_m(row_a.lat, row_a.lon, row_b.lat, row_b.lon)
                        <= DIST_THRESHOLD_M
                    ):
                        candidate_pairs += 1
                        uf.union(ia, ib)

    # Group rows by cluster root, in original file order within each cluster.
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    removed: set[int] = set()
    clusters = 0
    for members in groups.values():
        if len(members) == 1:
            continue
        clusters += 1
        # Prefer a node; among those (or among the ways) keep the lowest osm_id.
        nodes = [i for i in members if rows[i].osm_type == "node"]
        pool = nodes if nodes else members
        survivor = min(pool, key=lambda i: rows[i].osm_id)
        for i in members:
            if i != survivor:
                removed.add(i)

    survivors = [i for i in range(n) if i not in removed]
    return survivors, candidate_pairs, clusters, len(removed)


# --------------------------------------------------------------------------
# Step 4 + 5 -- class filter and stratified splits
# --------------------------------------------------------------------------


def make_splits(
    survivors: list[Row],
) -> tuple[dict[str, list[Row]], dict[str, int], set[str]]:
    """Filter rare classes, then split 80/10/10 per label.

    Returns (splits, class counts after dedup, set of kept labels).
    """
    counts = Counter(f"{row.key}={row.value}" for row in survivors)
    kept = {label for label, count in counts.items() if count >= MIN_CLASS_ROWS}
    filtered = [row for row in survivors if f"{row.key}={row.value}" in kept]

    by_label: dict[str, list[Row]] = defaultdict(list)
    for row in filtered:
        by_label[f"{row.key}={row.value}"].append(row)

    splits: dict[str, list[Row]] = {"train": [], "val": [], "test": []}
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda r: (r.osm_id, r.osm_type))
        # A fresh Random(42) per label: the shuffle of one label never depends
        # on the order labels are processed in.
        random.Random(SEED).shuffle(group)
        n = len(group)
        n_val = max(1, round(0.10 * n))
        n_test = max(1, round(0.10 * n))
        splits["train"].extend(group[n_val + n_test:])
        splits["val"].extend(group[n_val:n_val + n_test])
        splits["test"].extend(group[:n_val])

    return splits, counts, kept


# --------------------------------------------------------------------------
# Step 6 -- outputs
# --------------------------------------------------------------------------

# Total order so the CSV bytes never depend on processing order.
def row_order(row: Row) -> tuple:
    return (row.osm_id, row.osm_type, row.key, row.value, row.name, row.lat, row.lon)


def write_split(path: str, rows: list[Row]) -> int:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(OUTPUT_COLUMNS)
        for row in sorted(rows, key=row_order):
            writer.writerow(
                [
                    row.name,
                    f"{row.key}={row.value}",
                    row.key,
                    row.value,
                    row.osm_type,
                    row.osm_id,
                    f"{row.lat:.7f}",
                    f"{row.lon:.7f}",
                ]
            )
    return len(rows)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(path: str, lines: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> int:
    if not os.path.isfile(SRC):
        raise FileNotFoundError(f"input not found: {SRC}")
    os.makedirs(OUT_DIR, exist_ok=True)

    # Step 1 + 2
    rows, nameless, total = load_rows(SRC)
    named = len(rows)
    print(f"[1/6] read {total} rows -> {named} named, {nameless} nameless")

    # Step 3
    keep, candidate_pairs, clusters, removed = dedup(rows)
    print(
        f"[2/6] dedup: {candidate_pairs} candidate pairs, "
        f"{clusters} clusters, {removed} rows removed -> {len(keep)} rows"
    )
    survivors = [rows[i] for i in keep]

    # Step 4 + 5
    splits, class_counts, kept_labels = make_splits(survivors)
    classes_before = len(class_counts)
    classes_kept = len(kept_labels)
    final_rows = sum(len(v) for v in splits.values())
    dropped = len(survivors) - final_rows

    # Step 6
    paths = {name: os.path.join(OUT_DIR, f"{name}.csv") for name in ("train", "val", "test")}
    written = {name: write_split(paths[name], splits[name]) for name in ("train", "val", "test")}
    digests = {name: sha256_file(paths[name]) for name in ("train", "val", "test")}
    report_path = os.path.join(OUT_DIR, "cleaning_report.txt")

    per_class = sorted(
        ((label, n) for label, n in class_counts.items() if n >= MIN_CLASS_ROWS),
        key=lambda kv: (-kv[1], kv[0]),
    )

    lines = [
        "POI CLEANING REPORT",
        "===================",
        "",
        "input",
        f"  input rows               : {total}",
        f"  nameless rows            : {nameless}",
        f"  named rows               : {named}",
        "",
        "dedup (same name.lower()+key+value, distance <= 75.0 m)",
        f"  candidate pairs          : {candidate_pairs}",
        f"  clusters (size >= 2)     : {clusters}",
        f"  rows removed             : {removed}",
        f"  rows after dedup         : {len(survivors)}",
        "",
        f"class filter (>= {MIN_CLASS_ROWS} rows)",
        f"  classes before           : {classes_before}",
        f"  classes kept             : {classes_kept}",
        f"  rows dropped by filter   : {dropped}",
        "",
        "final table",
        f"  final rows               : {final_rows}",
        f"  final classes            : {classes_kept}",
        "",
        f"per-class counts ({classes_kept} classes, descending)",
    ]
    width = max(len(label) for label, _ in per_class)
    lines += [f"  {label.ljust(width)}  {count}" for label, count in per_class]
    lines += ["", "splits"]
    for name in ("train", "val", "test"):
        lines.append(f"  {name.ljust(5)} rows={written[name]}  sha256={digests[name]}")

    write_report(report_path, lines)
    print(f"[3/6] classes: {classes_before} before -> {classes_kept} kept, {dropped} rows dropped")
    print(f"[4/6] final table: {final_rows} rows across {classes_kept} classes")
    for name in ("train", "val", "test"):
        print(f"[5/6] {name}.csv: {written[name]} rows  sha256={digests[name]}")
    print(f"[6/6] report: {report_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
