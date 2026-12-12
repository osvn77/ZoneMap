import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .anatomy import (
    Core,
    FloatArray,
    binary,
    finite,
    grid_shape,
    normalize,
    propagate,
    reference_labels,
    resample,
    sector_centres,
    signed_mm,
    volume_ml,
)

CHANNELS = ("t2", "dwi1500", "adc", "dce")
COHORTS = ("development", "external", "silent", "pilot", "partner")


@dataclass(frozen=True, order=True)
class Entry:
    patient: int
    visit: int
    site: int
    cohort: str
    fold: int | None = None

    @property
    def filename(self) -> str:
        return f"{self.patient}_{self.visit}.npz"


def manifest(path: Path) -> list[Entry]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = ["patient", "visit", "site", "cohort"]
        if reader.fieldnames not in (headers, headers + ["fold"]):
            raise ValueError("unexpected columns")
        rows = [
            Entry(
                int(r["patient"]),
                int(r["visit"]),
                int(r["site"]),
                r["cohort"],
                int(r["fold"]) if r.get("fold") else None,
            )
            for r in reader
        ]
    if not rows:
        raise ValueError("no records")
    allocated: dict[int, tuple[int, str]] = {}
    visits = set()
    sites: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        if row.cohort not in COHORTS or min(row.patient, row.visit, row.site) < 0:
            raise ValueError("invalid allocation")
        if row.fold is not None and (row.cohort != "development" or row.fold not in range(5)):
            raise ValueError("unexpected fold assignment")
        group = "prospective" if row.cohort in ("silent", "pilot") else row.cohort
        if allocated.setdefault(row.patient, (row.site, group)) != (row.site, group):
            raise ValueError("patient crosses cohorts or sites")
        key = (row.patient, row.visit)
        if key in visits:
            raise ValueError("duplicate visit")
        visits.add(key)
        sites[row.cohort].add(row.site)
    if sites["external"] & sites["development"]:
        raise ValueError("external site overlap")
    return sorted(rows)


def folds(rows: list[Entry], seed: int) -> dict[int, int]:
    development = [r for r in rows if r.cohort == "development"]
    if any(r.fold is not None for r in development):
        locked: dict[int, int] = {}
        for r in development:
            if r.fold is None or r.fold not in range(5):
                raise ValueError("incomplete fold assignments")
            if locked.setdefault(r.patient, r.fold) != r.fold:
                raise ValueError("conflicting patient folds")
        if set(locked.values()) != set(range(5)):
            raise ValueError("expected five supplied folds")
        return locked
    by_site: dict[int, set[int]] = defaultdict(set)
    for row in rows:
        if row.cohort == "development":
            by_site[row.site].add(row.patient)
    rng = random.Random(seed)
    allocation = {}
    offset = 0
    for site in sorted(by_site):
        people = sorted(by_site[site])
        rng.shuffle(people)
        for i, p in enumerate(people):
            allocation[p] = (i + offset) % 5
        offset = (offset + len(people)) % 5
    if len(set(allocation.values())) != 5:
        raise ValueError("need five development groups")
    return allocation


class Partition(NamedTuple):
    training: list[Entry]
    calibration: list[Entry]
    holdout: list[Entry]


def partition(rows: list[Entry], seed: int, outer: int) -> Partition:
    if outer not in range(5):
        raise ValueError("fold out of range")
    allocation = folds(rows, seed)
    result = Partition([], [], [])
    for r in rows:
        if r.cohort != "development":
            continue
        k = allocation[r.patient]
        if k == outer:
            result.holdout.append(r)
        elif k == (outer + 1) % 5:
            result.calibration.append(r)
        else:
            result.training.append(r)
    return result


def history_tokens(history: FloatArray, prior_volume: float) -> FloatArray:
    if finite(history).shape != (6,):
        raise ValueError("six clinical measurements required")
    psa, density, months, modality, impression, biopsy = history
    if (
        min(psa, density, months) < 0
        or modality not in range(4)
        or biopsy not in (-1, 0, 1)
        or impression not in range(-1, 6)
    ):
        raise ValueError("invalid history")
    return np.array(
        [
            np.log1p(psa),
            np.log1p(density),
            months / 12,
            modality,
            np.log1p(prior_volume),
            impression,
            biopsy,
        ],
        dtype=float,
    )


def pathology(table: FloatArray, whole: bool) -> tuple[Tensor, Tensor]:
    if table.ndim != 2 or table.shape[1] != 4:
        raise ValueError("invalid core table")
    if not np.equal(finite(table[:, :2]), np.floor(table[:, :2])).all():
        raise ValueError("fractional category")
    binary(table[:, 3])
    cores = [Core(int(s), int(g), float(length), bool(side)) for s, g, length, side in table]
    positive, inside = reference_labels(cores, whole)
    return torch.tensor(positive, dtype=torch.float32), torch.tensor(inside, dtype=torch.long)


class Visit(NamedTuple):
    image: Tensor
    sectors: Tensor
    history: Tensor
    distances: Tensor
    recurrence: Tensor
    side: Tensor
    outline: Tensor
    patient: Tensor
    visit: Tensor
    site: Tensor


def read_visit(root: Path, row: Entry) -> Visit:
    with np.load(root / row.filename, allow_pickle=False) as archive:
        fields = {name: np.asarray(archive[name], dtype=float) for name in archive.files}
    missing = set(CHANNELS) - fields.keys()
    if missing:
        raise ValueError("missing sequence")
    if not has_reference(set(fields)) or fields["cores"].size == 0:
        raise ValueError("verified pathology required")
    reference = binary(fields["reference"])
    gland = binary(fields["gland"])
    reviewed = binary(fields["reviewed"])
    spacing = fields["spacing"]
    shape = grid_shape(gland.shape, spacing)
    for key in (*CHANNELS, "coil", "sectors", "reference", "reviewed"):
        if fields[key].shape != gland.shape:
            raise ValueError("incompatible lattice")
    if not reference.any() or not reviewed.any() or (reviewed & ~gland).any():
        raise ValueError("invalid treatment masks")
    prior = propagate(reference, fields["flow"], spacing)
    zone = resample(prior.astype(float), shape, True).astype(bool)
    prostate = resample(fields["gland"], shape, True).astype(bool)
    target = resample(fields["reviewed"], shape, True)
    if not target.any():
        raise ValueError("lost reference standard")
    atlas = fields["sectors"]
    if not np.isin(atlas, np.arange(13)).all():
        raise ValueError("invalid sector index")
    sectors = resample(atlas, shape, True).astype(np.int64)
    centres = sector_centres(sectors, prostate)
    distances = signed_mm(zone, centres)
    coil = resample(fields["coil"], shape)
    images = [normalize(resample(fields[key], shape), coil, prostate) for key in CHANNELS]
    images.extend([prostate.astype(float), zone.astype(float)])
    history = history_tokens(fields["history"], volume_ml(reference, tuple(spacing)))
    whole = binary(fields["whole_mount"]).item()
    y, side = pathology(fields["cores"], bool(whole))
    return Visit(
        torch.tensor(np.stack(images), dtype=torch.float32),
        torch.from_numpy(sectors),
        torch.tensor(history, dtype=torch.float32),
        torch.tensor(distances, dtype=torch.float32),
        y,
        side,
        torch.tensor(target[None], dtype=torch.float32),
        torch.tensor(row.patient),
        torch.tensor(row.visit),
        torch.tensor(row.site),
    )


REFERENCE_FIELDS = frozenset(("cores", "whole_mount"))


def has_reference(names: set[str]) -> bool:
    present = REFERENCE_FIELDS & names
    if present and present != REFERENCE_FIELDS:
        raise ValueError("incomplete pathology fields")
    if present and "reviewed" not in names:
        raise ValueError("verified visit lacks reviewed outline")
    return bool(present)


def exclusions(flagged: dict[Entry, list[str]]) -> dict[str, int]:
    return {
        "missing_imaging": sum(bool(set(items) & set(CHANNELS)) for items in flagged.values()),
        "without_reference": sum("unverified" in items for items in flagged.values()),
    }


def screen(root: Path, rows: list[Entry]) -> tuple[list[Entry], dict[Entry, list[str]]]:
    eligible = []
    flagged = {}
    for row in rows:
        with np.load(root / row.filename, allow_pickle=False) as f:
            absent = sorted(set(CHANNELS) - set(f.files))
            if not has_reference(set(f.files)):
                absent.append("unverified")
            elif f["cores"].size == 0:
                raise ValueError("empty pathology is not a negative reference")
        if absent:
            flagged[row] = absent
        else:
            eligible.append(row)
    return eligible, flagged


class Series(Dataset[Visit]):
    def __init__(self, root: Path, rows: list[Entry]) -> None:
        self.root = root
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Visit:
        return read_visit(self.root, self.rows[index])
