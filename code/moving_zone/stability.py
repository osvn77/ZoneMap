from dataclasses import dataclass

import numpy as np

from .anatomy import FloatArray, Labels, Mask, finite, probabilities
from .operating import Cut, VisitLevel, select, transported_ppv
from .statistics import (
    Resampled,
    agreement_icc,
    aligned,
    cluster_draws,
    clustered_side,
    confusion,
    kappa,
)


@dataclass(frozen=True)
class Repeats:
    icc: Resampled
    mean_absolute_change: float
    side_agreement: float
    accuracy_change: Resampled
    participants: int
    observations: int


def stability(
    patient: Labels,
    days: FloatArray,
    first: FloatArray,
    second: FloatArray,
    actual: Mask,
    initial: Mask,
    later: Mask,
    seed: int,
    repeats: int = 2000,
) -> Repeats:
    aligned(patient, days, first, second, actual, initial, later)
    probabilities(first)
    probabilities(second)
    if ((finite(days) < 0) | (days > 30)).any():
        raise ValueError("outside paired scan interval")

    def icc(i: Labels) -> float:
        if np.ptp(first[i]) == 0 and np.ptp(second[i]) == 0:
            return float("nan")
        return agreement_icc(first[i], second[i])

    return Repeats(
        cluster_draws(patient, icc, seed, repeats),
        float(np.abs(first - second).mean()),
        float((initial == later).mean()),
        clustered_side(patient, actual, later, seed, repeats, initial),
        len(np.unique(patient)),
        len(patient),
    )


@dataclass(frozen=True)
class Overrides:
    cases: int
    independent: float
    model: float
    assisted: float
    reader_kappa: float
    corrected: int
    introduced: int
    unchanged_errors: int
    switches: int
    net: int


def reader_results(truth: Mask, alone: Mask, model: Mask, assisted: Mask) -> Overrides:
    n = aligned(truth, alone, model, assisted)
    errors = model != truth
    team_errors = assisted != truth
    corrected = int((errors & ~team_errors).sum())
    introduced = int((team_errors & ~errors).sum())
    return Overrides(
        n,
        confusion(truth, alone).balanced(),
        confusion(truth, model).balanced(),
        confusion(truth, assisted).balanced(),
        kappa(alone.astype(int), assisted.astype(int)),
        corrected,
        introduced,
        int((errors & team_errors).sum()),
        int((model != assisted).sum()),
        corrected - introduced,
    )


def reader_strata(
    truth: Mask,
    alone: Mask,
    model: Mask,
    assisted: Mask,
    risk: FloatArray,
    distance: FloatArray,
) -> dict[str, Overrides]:
    aligned(truth, alone, model, assisted, risk, distance)
    groups = {
        "uncertain": (probabilities(risk) >= 0.35) & (risk <= 0.65),
        "boundary": np.abs(finite(distance)) <= 3,
        "pooled": np.ones_like(truth),
    }
    result = {}
    for key, index in groups.items():
        if len(np.unique(truth[index])) == 2:
            result[key] = reader_results(
                truth[index], alone[index], model[index], assisted[index]
            )
    return result


def risk_mass(risk: FloatArray, weights: FloatArray | None = None) -> FloatArray:
    aligned(risk)
    if weights is not None:
        aligned(risk, weights)
        if (finite(weights) < 0).any() or not weights.sum():
            raise ValueError("invalid sample weights")
    hist = np.histogram(probabilities(risk), bins=10, range=(0, 1), weights=weights)[0]
    return np.asarray(hist / hist.sum(), dtype=float)


def total_variation(
    reference: FloatArray, current: FloatArray, weights: FloatArray | None = None
) -> float:
    return float(np.abs(risk_mass(reference) - risk_mass(current, weights)).sum() / 2)


@dataclass(frozen=True)
class Shift:
    distance: float
    flags_per_visit: float
    burden_trigger: bool
    distribution_trigger: bool


def audit_shift(
    reference: FloatArray,
    current: FloatArray,
    threshold: float,
    weights: FloatArray | None = None,
) -> Shift:
    if not 0 <= threshold <= 1:
        raise ValueError("invalid locked risk")
    tv = total_variation(reference, current, weights)
    baseline = float((reference >= threshold).mean() * 12)
    flags = float(np.average(current >= threshold, weights=weights) * 12)
    return Shift(tv, flags, flags > baseline * 4 / 3, tv > 0.030 + 1e-12)


def double_low_field(low: Mask) -> FloatArray:
    aligned(low)
    share = low.mean()
    if share > 0.5:
        raise ValueError("cannot double fraction")
    return np.where(low, 2.0, (1 - 2 * share) / (1 - share))


def prevalence_stress(y: Mask, flags: Mask) -> dict[str, float]:
    matrix = confusion(y, flags)
    sensitivity = matrix.tp / (matrix.tp + matrix.fn)
    specificity = matrix.tn / (matrix.tn + matrix.fp)
    return {
        key: transported_ppv(float(y.mean()) * ratio, sensitivity, specificity)
        for key, ratio in (("decreased", 0.7), ("observed", 1.0), ("increased", 1.3))
    }


def weekly(
    reference: FloatArray, week: Labels, scores: FloatArray, threshold: float
) -> dict[int, Shift]:
    aligned(week, scores)
    return {
        int(w): audit_shift(reference, scores[week == w], threshold) for w in np.unique(week)
    }


def quarterly(quarter: Labels, elapsed: Labels, level: VisitLevel) -> dict[int, Cut]:
    aligned(quarter, elapsed, level.outcome, level.maximum)
    order = np.argsort(elapsed, kind="stable")
    if (np.diff(quarter[order]) < 0).any():
        raise ValueError("quarters out of sequence")
    reviews = {}
    for q in np.unique(quarter):
        past = order[quarter[order] <= q]
        if len(past) >= 200:
            i = past[-200:]
            reviews[int(q)] = select(VisitLevel(level.outcome[i], level.maximum[i]))
    return reviews
