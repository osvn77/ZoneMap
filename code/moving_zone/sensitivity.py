from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from .adaptation import Budget
from .anatomy import FloatArray, Mask, finite, probabilities
from .fitting import set_seed
from .operating import Lock
from .records import Entry
from .stability import audit_shift, double_low_field, prevalence_stress
from .statistics import aligned
from .validation import Observations, collect, describe
from .windows import Mapper


def weighted_auc(y: Mask, risk: FloatArray, weight: FloatArray) -> float:
    aligned(y, risk, weight)
    if (finite(weight) < 0).any():
        raise ValueError("negative weight")
    unique, index = np.unique(probabilities(risk), return_inverse=True)
    cases = np.bincount(index, weights=weight * y, minlength=len(unique))
    controls = np.bincount(index, weights=weight * ~y, minlength=len(unique))
    pairs = cases.sum() * controls.sum()
    if pairs <= 0:
        raise ValueError("no case-control pairs")
    lower = np.cumsum(controls) - controls
    return float(cases @ (lower + controls / 2) / pairs)


def weighted_accuracy(y: Mask, assigned: Mask, weight: FloatArray) -> float:
    aligned(y, assigned, weight)
    if (finite(weight) < 0).any() or not weight[y].sum() or not weight[~y].sum():
        raise ValueError("both sides require mass")
    positive = np.average(assigned[y], weights=weight[y])
    negative = np.average(~assigned[~y], weights=weight[~y])
    return float((positive + negative) * 0.5)


def prior_weights(y: Mask, factor: float) -> FloatArray:
    aligned(y)
    prevalence = float(y.mean())
    if not 0 < prevalence < 1 or not 0 < factor * prevalence < 1:
        raise ValueError("invalid prior shift")
    return np.where(y, factor, (1 - factor * prevalence) / (1 - prevalence))


@dataclass(frozen=True)
class Condition:
    name: str
    observed: Observations
    weights: FloatArray

    def __post_init__(self) -> None:
        aligned(self.observed.patient, self.weights)
        if not self.name or np.any(finite(self.weights) < 0) or self.weights.sum() == 0:
            raise ValueError("invalid condition")


def check_pairing(original: Observations, perturbed: Observations) -> None:
    for name in ("patient", "visit", "site", "y", "truth"):
        if not np.array_equal(getattr(original, name), getattr(perturbed, name)):
            raise ValueError("unmatched perturbation")


def scenario(base: Observations, test: Condition, lock: Lock) -> dict[str, Any]:
    o = test.observed
    check_pairing(base, o)
    weights = test.weights
    reference = expit(base.logits / lock.temperature)
    risk = expit(o.logits / lock.temperature)
    threshold = lock.cut.threshold
    shift = audit_shift(reference, risk, threshold, weights)
    flagged = risk >= threshold
    selected = o.assigned()
    ppv = (
        float(np.average(o.y[flagged], weights=weights[flagged]))
        if weights[flagged].sum()
        else None
    )
    result: dict[str, Any] = {
        "condition": test.name,
        "auroc": weighted_auc(o.y, risk, weights),
        "abstention": float(np.average(o.decision < 0, weights=weights)),
        "prevalence": float(np.average(o.y, weights=weights)),
        "ppv": ppv,
        "drift": asdict(shift),
    }
    if weights[selected & (o.truth == 1)].sum() and weights[selected & (o.truth == 0)].sum():
        result["balanced_accuracy"] = weighted_accuracy(
            o.truth[selected] == 1, o.decision[selected] == 1, weights[selected]
        )
    return result


def stress(
    base: Observations,
    low_field: Mask,
    segmentation: Observations,
    interval: Observations,
    combined: Observations,
    lock: Lock,
) -> dict[str, Any]:
    aligned(base.patient, low_field)
    unit = np.ones(len(low_field))
    scanner = double_low_field(low_field)
    conditions = [
        Condition("unshifted", base, unit),
        Condition("double_low_field", base, scanner),
        Condition("segmentation_error_1.5", segmentation, unit),
        Condition("interval_18_months", interval, unit),
    ]
    for factor, name in ((0.7, "decrease"), (1.3, "increase")):
        conditions.append(Condition(name, base, prior_weights(base.y, factor)))
        conditions.append(
            Condition(name + "_joint", combined, scanner * prior_weights(base.y, factor))
        )
    alerts = expit(base.logits / lock.temperature) >= lock.cut.threshold
    return {
        "transported_ppv": prevalence_stress(base.y, alerts),
        "scenarios": [scenario(base, c, lock) for c in conditions],
    }


def budget_sweep(
    model: Mapper, root: Path, entries: list[Entry], lock: Lock, budget: Budget, seed: int
) -> dict[int, dict[str, Any]]:
    if not entries or any(e.cohort != "silent" for e in entries):
        raise ValueError("requires paired silent observations")
    result = {}
    reference = None
    for count in (8, 12, 20):
        set_seed(seed)
        o = collect(model, root, entries, replace(budget, steps=count), lock)
        if reference is None:
            reference = o
        else:
            check_pairing(reference, o)
        risk = expit(o.logits / lock.temperature)
        result[count] = describe(o, risk, lock.cut.threshold)
    return result


@dataclass(frozen=True)
class Margin:
    total: int
    positive: int
    fixed_inside: int
    moving_inside: int
    switched: int
    lost: int
    gained: int
    indeterminate: int


def margin_counts(o: Observations, fixed: Mask, current: Mask, width: float = 3.0) -> Margin:
    aligned(o.y, fixed, current)
    if width < 0:
        raise ValueError("negative margin width")
    near = np.abs(o.distance) <= width
    cases = near & o.y
    lost = cases & fixed & ~current
    gained = cases & ~fixed & current
    return Margin(
        int(near.sum()),
        int(cases.sum()),
        int((cases & fixed).sum()),
        int((cases & current).sum()),
        int((lost | gained).sum()),
        int(lost.sum()),
        int(gained.sum()),
        int((near & (o.decision < 0)).sum()),
    )


def rim_signature(o: Observations, risk: FloatArray) -> float:
    aligned(o.y, risk)
    band = (np.abs(o.distance) <= 3) & ~o.y
    if not band.any():
        raise ValueError("no negative boundary sectors")
    return float(probabilities(risk)[band].mean())
