from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Sequence
from zipfile import ZipFile

import numpy as np

from .anatomy import binary, finite
from .records import (
    CHANNELS,
    REFERENCE_FIELDS,
    Entry,
    folds,
    has_reference,
    manifest,
    partition,
    read_visit,
)

REQUIRED = frozenset(
    (
        "coil",
        "gland",
        "sectors",
        "reference",
        "flow",
        "spacing",
        "history",
    )
)
ALLOWED = REQUIRED.union(CHANNELS, REFERENCE_FIELDS, {"reviewed"})


def file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def allocation_digest(entries: Sequence[Entry]) -> str:
    digest = sha256()
    for e in sorted(entries):
        value = f"{e.patient},{e.visit},{e.site},{e.cohort}\n"
        digest.update(value.encode("ascii"))
        if e.fold is not None:
            digest.update(f"fold={e.fold}\n".encode("ascii"))
    return digest.hexdigest()


def content_digest(root: Path, entries: Sequence[Entry]) -> str:
    digest = sha256()
    digest.update(allocation_digest(entries).encode("ascii"))
    for e in sorted(entries):
        digest.update(file_digest(root / e.filename).encode("ascii"))
    return digest.hexdigest()


def archive_keys(path: Path) -> set[str]:
    with ZipFile(path) as archive:
        members = archive.namelist()
    if any(not f.endswith(".npy") for f in members):
        raise ValueError("non-array member")
    names = {name[:-4] for name in members}
    if len(names) != len(members):
        raise ValueError("duplicate array")
    if names - ALLOWED:
        raise ValueError("unrecognized fields")
    if not REQUIRED <= names:
        raise ValueError("missing structural field")
    return names


@dataclass(frozen=True)
class Inspection:
    missing: tuple[str, ...]
    fingerprint: str | None
    shape: tuple[int, ...] | None
    months: float
    modality: int
    positives: int
    unresolved: int
    near: int
    gland_ml: float
    zone_ml: float
    dice: float | None


def inspect_visit(root: Path, entry: Entry) -> Inspection:
    path = root / entry.filename
    names = archive_keys(path)
    missing = tuple(sorted(set(CHANNELS) - names))
    digest = sha256()
    with np.load(path, allow_pickle=False) as data:
        for name in sorted(names):
            array = data[name]
            if array.dtype.kind not in "biuf":
                raise ValueError("non-numeric field")
            if name in CHANNELS:
                digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
                digest.update(np.ascontiguousarray(array, dtype="<f4").tobytes())
        history = finite(np.asarray(data["history"], dtype=float))
        if history.shape != (6,) or history[2] < 0 or history[3] not in range(4):
            raise ValueError("invalid clinical history")
        months = float(history[2])
        modality = int(history[3])
        if not has_reference(names):
            return Inspection(
                (*missing, "unverified"),
                digest.hexdigest() if not missing else None,
                None,
                months,
                modality,
                0,
                0,
                0,
                0.0,
                0.0,
                None,
            )
        if data["cores"].size == 0:
            raise ValueError("empty pathology")
        if data["whole_mount"].size != 1:
            raise ValueError("invalid reference classification")
        binary(data["whole_mount"])
    if missing:
        return Inspection(missing, None, None, months, modality, 0, 0, 0, 0.0, 0.0, None)
    v = read_visit(root, entry)
    mask = v.image[5].bool()
    reviewed = v.outline[0].bool()
    intersection = int((mask & reviewed).sum())
    denominator = int(mask.sum() + reviewed.sum())
    dice = 2 * intersection / denominator
    unresolved = int(((v.side < 0) & v.recurrence.bool()).sum())
    return Inspection(
        (),
        digest.hexdigest(),
        tuple(v.sectors.shape),
        months,
        modality,
        int(v.recurrence.sum()),
        unresolved,
        int((v.distances.abs() <= 3).sum()),
        float(v.image[4].sum()) * 0.00075,
        float(mask.sum()) * 0.00075,
        dice,
    )


@dataclass
class Inventory:
    people: set[int] = field(default_factory=set)
    sites: set[int] = field(default_factory=set)
    missing: Counter[str] = field(default_factory=Counter)
    shapes: Counter[tuple[int, ...]] = field(default_factory=Counter)
    encounters: int = 0
    excluded: int = 0
    positive: int = 0
    unresolved: int = 0
    boundary: int = 0
    overlap: list[float] = field(default_factory=list)
    gland: list[float] = field(default_factory=list)
    zone: list[float] = field(default_factory=list)

    def include(self, row: Entry, result: Inspection) -> None:
        self.people.add(row.patient)
        self.sites.add(row.site)
        self.encounters += 1
        if result.missing:
            self.excluded += 1
            self.missing.update(result.missing)
            return
        if result.shape is None or result.dice is None:
            raise ValueError("incomplete inspection")
        self.shapes[result.shape] += 1
        self.positive += result.positives
        self.unresolved += result.unresolved
        self.boundary += result.near
        self.overlap.append(result.dice)
        self.gland.append(result.gland_ml)
        self.zone.append(result.zone_ml)

    def summary(self) -> dict[str, Any]:
        sectors = (self.encounters - self.excluded) * 12
        return {
            "participants": len(self.people),
            "sites": len(self.sites),
            "visits": self.encounters,
            "missing_sequences": {k: v for k, v in self.missing.items() if k in CHANNELS},
            "visits_without_pathology": self.missing["unverified"],
            "verified_visits": self.encounters - self.missing["unverified"],
            "evaluable_visits": sectors // 12,
            "excluded_visits": self.excluded,
            "sectors": sectors,
            "positive_sectors": self.positive,
            "unresolved_side": self.unresolved,
            "boundary_sectors": self.boundary,
            "grid_counts": {"x".join(map(str, k)): v for k, v in self.shapes.items()},
            "median_propagation_dice": float(np.median(self.overlap)) if self.overlap else None,
            "median_gland_ml": float(np.median(self.gland)) if self.gland else None,
            "median_zone_ml": float(np.median(self.zone)) if self.zone else None,
        }


@dataclass(frozen=True)
class SplitAudit:
    fold: int
    training: int
    inner: int
    held: int
    visits: int
    sites: int
    min_site_people: int
    max_site_people: int


def audit_splits(entries: list[Entry], seed: int) -> list[SplitAudit]:
    allocation = folds(entries, seed)
    sites = {r.site for r in entries if r.cohort == "development"}
    summaries = []
    tested: set[int] = set()
    by_site: dict[int, list[int]] = defaultdict(list)
    for k in range(5):
        split = partition(entries, seed, k)
        training, inner, held = [{r.patient for r in part} for part in split]
        if held & tested or training & inner or held & (training | inner):
            raise ValueError("overlapping split")
        if training | inner | held != set(allocation):
            raise ValueError("omitted people")
        tested.update(held)
        counts = [len({r.patient for r in split.holdout if r.site == s}) for s in sorted(sites)]
        for site, count in zip(sorted(sites), counts, strict=True):
            by_site[site].append(count)
        summaries.append(
            SplitAudit(
                k,
                len(training),
                len(inner),
                len(held),
                len(split.holdout),
                sum(n > 0 for n in counts),
                min(counts),
                max(counts),
            )
        )
    if tested != set(allocation):
        raise ValueError("missing outer fold")
    if not any(r.fold is not None for r in entries) and any(
        max(v) - min(v) > 1 for v in by_site.values()
    ):
        raise ValueError("unbalanced site allocation")
    return summaries


def inspect_dataset(root: Path, seed: int, include_external: bool = False) -> dict[str, Any]:
    rows = manifest(root / "index.csv")
    selected = [r for r in rows if include_external or r.cohort == "development"]
    inventory: dict[str, Inventory] = defaultdict(Inventory)
    fingerprints: dict[str, Entry] = {}
    history: dict[int, tuple[float, int]] = {}
    for row in selected:
        info = inspect_visit(root, row)
        if info.fingerprint is not None:
            if info.fingerprint in fingerprints:
                raise ValueError("duplicate imaging volumes")
            fingerprints[info.fingerprint] = row
        previous = history.get(row.patient)
        if previous is not None:
            if previous[1] != info.modality:
                raise ValueError("modality changed")
            if previous[0] > info.months:
                raise ValueError("nonchronological encounter number")
        history[row.patient] = (info.months, info.modality)
        inventory[row.cohort].include(row, info)
    return {
        "content_sha256": content_digest(root, selected),
        "bytes": sum((root / e.filename).stat().st_size for e in selected),
        "groups": {k: v.summary() for k, v in inventory.items()},
        "splits": [asdict(s) for s in audit_splits(rows, seed)],
    }
