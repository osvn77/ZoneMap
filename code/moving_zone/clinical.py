from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from scipy.special import expit

from .anatomy import FloatArray, Labels, Mask, finite
from .comparators import logistic, reader_design, velocity
from .operating import Cut, calibrate, decision_curve, select, visits
from .records import Entry, folds, partition
from .statistics import aligned, auroc, clustered_auc, confusion, ece


@dataclass(frozen=True)
class ClinicalVisit:
    row: Entry
    interval: FloatArray
    psa: FloatArray
    gland_ml: float
    consensus: FloatArray
    positive: Mask

    def __post_init__(self) -> None:
        if self.row.cohort not in ("development", "external", "silent"):
            raise ValueError("ineligible clinical cohort")
        if self.consensus.shape != (12,) or self.positive.shape != (12,):
            raise ValueError("expected twelve clinical sectors")
        if self.positive.dtype != np.dtype(bool):
            raise ValueError("expected verified binary reference")
        if not np.isin(self.consensus, np.arange(1, 6)).all():
            raise ValueError("consensus categories required")
        aligned(self.interval, self.psa)
        if len(self.psa) < 2 or np.any(np.diff(finite(self.interval)) <= 0):
            raise ValueError("unordered PSA samples")
        if np.any(finite(self.psa) < 0) or not np.isfinite(self.gland_ml) or self.gland_ml <= 0:
            raise ValueError("invalid PSA measurement")

    @property
    def density(self) -> float:
        return float(self.psa[-1]) / self.gland_ml

    @property
    def slope(self) -> float:
        return velocity(self.interval, self.psa, float(self.interval[-1]))


@dataclass(frozen=True)
class ClinicalMatrix:
    patient: Labels
    encounter: Labels
    truth: Mask
    consensus: FloatArray
    density: FloatArray
    slope: FloatArray

    def design(self, arm: str) -> FloatArray:
        if arm == "clinical":
            return reader_design(self.density, self.slope)
        if arm == "augmented":
            return reader_design(self.density, self.slope, self.consensus)
        raise ValueError("unknown fitted comparator")


def clinical_matrix(visits_in: Sequence[ClinicalVisit]) -> ClinicalMatrix:
    if not visits_in:
        raise ValueError("no observations")
    seen = set()
    for v in visits_in:
        key = v.row.patient, v.row.visit
        if key in seen:
            raise ValueError("duplicate clinical visit")
        seen.add(key)
    return ClinicalMatrix(
        np.repeat([v.row.patient for v in visits_in], 12),
        np.repeat([v.row.visit for v in visits_in], 12),
        np.concatenate([v.positive for v in visits_in]),
        np.concatenate([v.consensus for v in visits_in]),
        np.repeat([v.density for v in visits_in], 12),
        np.repeat([v.slope for v in visits_in], 12),
    )


@dataclass(frozen=True)
class ClinicalScores:
    patient: Labels
    visit: Labels
    truth: Mask
    risk: FloatArray
    flag: Mask
    operating: Cut
    temperature: float | None


def clinical_arm(
    training: ClinicalMatrix, inner: ClinicalMatrix, test: ClinicalMatrix, arm: str
) -> ClinicalScores:
    train_set = set(training.patient)
    inner_set = set(inner.patient)
    test_set = set(test.patient)
    if train_set & inner_set or inner_set & test_set or test_set & train_set:
        raise ValueError("clinical partition overlap")
    if arm == "consensus":
        inner_score = inner.consensus / 5
        cut = select(visits(inner.patient, inner.encounter, inner.truth, inner_score))
        risk = test.consensus / 5
        scale = None
    else:
        model = logistic(training.design(arm), training.truth)
        inner_logits = model.logits(inner.design(arm))
        lock = calibrate(inner.patient, inner.encounter, inner.truth, inner_logits)
        cut = lock.cut
        scale = lock.temperature
        risk = expit(model.logits(test.design(arm)) / scale)
    return ClinicalScores(
        test.patient, test.encounter, test.truth, risk, risk >= cut.threshold, cut, scale
    )


def clinical_analysis(
    data: Sequence[ClinicalVisit], seed: int, repeats: int = 2000
) -> dict[str, Any]:
    entries = [v.row for v in data if v.row.cohort == "development"]
    lookup = {v.row: v for v in data}
    if len(lookup) != len(data):
        raise ValueError("duplicate observation")
    assignment = folds(entries, seed)
    arms: dict[str, list[ClinicalScores]] = {
        name: [] for name in ("clinical", "consensus", "augmented")
    }
    for i in range(5):
        split = partition(entries, seed, i)
        matrices = [clinical_matrix([lookup[e] for e in rows]) for rows in split]
        for name, parts in arms.items():
            parts.append(clinical_arm(matrices[0], matrices[1], matrices[2], name))
    reports = {}
    for name, parts in arms.items():
        patients = np.concatenate([p.patient for p in parts])
        encounters = np.concatenate([p.visit for p in parts])
        if set(patients) != set(assignment):
            raise ValueError("incomplete clinical folds")
        y = np.concatenate([p.truth for p in parts])
        risk = np.concatenate([p.risk for p in parts])
        flags = np.concatenate([p.flag for p in parts])
        counts = confusion(y, flags)
        results: dict[str, Any] = {
            "sectors": len(y),
            "participants": len(set(patients)),
            "counts": asdict(counts),
            "rates": counts.rates(),
            "auroc": auroc(y, risk),
            "clustered": asdict(clustered_auc(patients, y, risk, seed, repeats)),
            "points": [asdict(p.operating) for p in parts],
            "flags_per_visit": float(flags.mean() * 12),
        }
        if name != "consensus":
            results["ece"] = ece(y, risk)
            results["curve"] = [
                asdict(u) for u in decision_curve(visits(patients, encounters, y, risk))
            ]
            results["temperatures"] = [p.temperature for p in parts]
        reports[name] = results
    return reports
