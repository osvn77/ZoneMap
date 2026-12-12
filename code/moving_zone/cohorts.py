from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .pathway import Distribution, distribution

MODALITIES = ("hifu", "cryo", "ire", "laser")
LOCATIONS = ("posterior", "anterior", "apical")


@dataclass(frozen=True)
class Screening:
    localized: bool
    confirmed: bool
    modalities: int
    has_scan: bool
    months: float
    prior_whole_gland: bool
    mapped: bool
    has_baseline: bool

    def exclusion(self, prospective: bool = False, window: float = 12) -> str | None:
        if not self.localized or not self.confirmed:
            return "diagnosis"
        if self.modalities != 1:
            return "modality"
        if self.prior_whole_gland:
            return "prior_treatment"
        if not self.has_scan:
            return "missing_scan"
        if prospective and not self.has_baseline:
            return "missing_baseline"
        if not np.isfinite(self.months) or self.months < (window if prospective else 12):
            return "followup"
        if not self.mapped and not prospective:
            return "unmapped"
        return None


@dataclass(frozen=True)
class Baseline:
    patient: int
    site: int
    age: float
    psa: float
    prostate_ml: float
    grade: int
    modality: str
    location: str
    charlson: int
    followup: float
    visits: int
    biopsies: int
    positive: int
    sides: frozenset[bool]

    def __post_init__(self) -> None:
        if self.modality not in MODALITIES or self.location not in LOCATIONS:
            raise ValueError("unsupported clinical stratum")
        if self.grade not in range(1, 6) or self.charlson < 0:
            raise ValueError("invalid grade or comorbidity")
        if not 0 <= self.biopsies <= self.visits or self.visits < 1:
            raise ValueError("invalid followup counts")
        if (
            not 0 <= self.positive <= 12 * self.biopsies
            or bool(self.sides) != bool(self.positive)
            or len(self.sides) > self.positive
        ):
            raise ValueError("inconsistent recurrence")
        if self.prostate_ml <= 0 or self.age <= 0 or min(self.psa, self.followup) < 0:
            raise ValueError("invalid measurements")

    @property
    def compartment(self) -> str:
        if len(self.sides) == 2:
            return "mixed"
        if not self.sides:
            return "negative"
        return "inside" if True in self.sides else "outside"


@dataclass(frozen=True)
class Population:
    people: int
    visits: int
    biopsied_visits: int
    sectors: int
    positive: int
    prevalence: float | None
    numeric: dict[str, Distribution | None]
    categories: dict[str, dict[str, int]]
    comorbid: int


def baseline(rows: Sequence[Baseline]) -> Population:
    if not rows or len({r.patient for r in rows}) != len(rows):
        raise ValueError("expected one record per participant")
    numeric = {
        name: distribution(getattr(r, name) for r in rows)
        for name in ("age", "psa", "prostate_ml", "followup", "visits")
    }
    numeric["density"] = distribution(r.psa / r.prostate_ml for r in rows)
    categories = {
        name: dict(Counter(str(getattr(r, name)) for r in rows))
        for name in ("site", "grade", "modality", "location", "compartment")
    }
    biopsies = sum(r.biopsies for r in rows)
    sectors = 12 * biopsies
    positives = sum(r.positive for r in rows)
    return Population(
        len(rows),
        sum(r.visits for r in rows),
        biopsies,
        sectors,
        positives,
        positives / sectors if sectors else None,
        numeric,
        categories,
        sum(r.charlson >= 2 for r in rows),
    )


@dataclass(frozen=True)
class FollowUp:
    patient: int
    modality: str
    baseline_ml: float
    month24_ml: float
    margin: bool
    fixed: frozenset[bool]
    moving: frozenset[bool]
    multifocal: bool

    def __post_init__(self) -> None:
        if self.modality not in MODALITIES or self.baseline_ml <= 0 or self.month24_ml < 0:
            raise ValueError("invalid longitudinal measurements")
        if bool(self.fixed) != bool(self.moving) or (self.margin and not self.fixed):
            raise ValueError("inconsistent recurrence sets")
        if not self.multifocal and max(len(self.fixed), len(self.moving)) > 1:
            raise ValueError("mixed recurrence needs multiple foci")

    @property
    def contraction(self) -> float:
        return 1 - self.month24_ml / self.baseline_ml

    @property
    def changed(self) -> bool:
        return self.fixed != self.moving

    @property
    def pathway_difference(self) -> bool:
        return not self.multifocal and (True in self.fixed) != (True in self.moving)


@dataclass(frozen=True)
class Change:
    people: int
    reference: Distribution | None
    later: Distribution | None
    contraction: Distribution | None
    margin: int
    recurrent: int
    reattributed: int
    pathway: int
    reattributed_per100: float | None
    pathway_per100: float | None


def longitudinal(rows: Sequence[FollowUp]) -> dict[str, Change]:
    if not rows or len({r.patient for r in rows}) != len(rows):
        raise ValueError("expected unique followup records")
    strata: dict[str, list[FollowUp]] = defaultdict(list)
    for r in rows:
        strata[r.modality].append(r)
        strata["pooled"].append(r)
    result = {}
    for label, group in strata.items():
        total = sum(bool(r.fixed) for r in group)
        changed = sum(r.changed for r in group)
        pathway = sum(r.pathway_difference for r in group)
        result[label] = Change(
            len(group),
            distribution(r.baseline_ml for r in group),
            distribution(r.month24_ml for r in group),
            distribution(r.contraction for r in group),
            sum(r.margin for r in group),
            total,
            changed,
            pathway,
            100 * changed / total if total else None,
            100 * pathway / total if total else None,
        )
    return result
