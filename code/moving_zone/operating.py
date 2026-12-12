from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from .anatomy import FloatArray, Labels, Mask, finite, probabilities
from .statistics import aligned, confusion


def temperature(logits: FloatArray, y: Mask) -> float:
    aligned(logits, y)
    finite(logits)
    if y.all() or not y.any():
        raise ValueError("one class in calibration")

    def objective(log_t: float) -> float:
        z = logits / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - y * z))

    result = minimize_scalar(objective, bounds=(-6, 6), method="bounded")
    if not result.success:
        raise ArithmeticError("temperature fit failed")
    return float(np.exp(result.x))


def uncertainty(p: FloatArray) -> FloatArray:
    safe = np.clip(probabilities(p).astype(np.float64), 1e-15, 1 - 1e-15)
    return np.asarray(-safe * np.log(safe) - (1 - safe) * np.log1p(-safe), dtype=float)


class VisitLevel(NamedTuple):
    outcome: Mask
    maximum: FloatArray


def visits(patient: Labels, visit: Labels, y: Mask, risk: FloatArray) -> VisitLevel:
    aligned(patient, visit, y, risk)
    pairs = np.stack((patient, visit), axis=1)
    unique, indices = np.unique(pairs, axis=0, return_inverse=True)
    maximum = np.zeros(len(unique))
    case = np.zeros(len(unique), dtype=bool)
    np.maximum.at(maximum, indices, probabilities(risk))
    np.logical_or.at(case, indices, y)
    return VisitLevel(case, maximum)


@dataclass(frozen=True)
class Cut:
    threshold: float
    benefit: float
    ppv: float


def select(level: VisitLevel) -> Cut:
    y, risk = level
    n = aligned(y, risk)
    order = np.argsort(-probabilities(risk))
    ranked = risk[order]
    tp = np.cumsum(y[order])
    positive = np.arange(1, n + 1)
    ppv = tp / positive
    benefit = (tp - (positive - tp) * (0.20 / 0.80)) / n
    eligible = np.r_[ranked[:-1] != ranked[1:], True] & (ppv >= 0.4)
    if not eligible.any():
        raise ValueError("no feasible operating point")
    best = int(np.argmax(np.where(eligible, benefit, -np.inf)))
    return Cut(float(ranked[best]), float(benefit[best]), float(ppv[best]))


@dataclass(frozen=True)
class Lock:
    temperature: float
    entropy90: float
    cut: Cut


def calibrate(patient: Labels, visit: Labels, y: Mask, logits: FloatArray) -> Lock:
    t = temperature(logits, y)
    risk = expit(logits / t)
    cut = select(visits(patient, visit, y, risk))
    return Lock(t, float(np.quantile(uncertainty(risk), 0.9)), cut)


@dataclass(frozen=True)
class Utility:
    pt: float
    model: float
    all_visits: float
    none: float


def decision_curve(level: VisitLevel) -> list[Utility]:
    y, risk = level
    probabilities(risk)
    result = []
    prior = float(y.mean())
    for i in range(5, 41):
        pt = i / 100
        benefit = confusion(y, risk >= pt).benefit(pt)
        result.append(Utility(pt, benefit, prior - (1 - prior) * pt / (1 - pt), 0.0))
    return result


def transported_ppv(prevalence: float, sensitivity: float, specificity: float) -> float:
    probabilities(np.array([prevalence, sensitivity, specificity]))
    positive = sensitivity * prevalence
    false = (1 - specificity) * (1 - prevalence)
    if positive + false == 0:
        raise ValueError("no predicted positives")
    return positive / (positive + false)


def expected_flags(prevalence: float, sensitivity: float, specificity: float) -> float:
    probabilities(np.array([prevalence, sensitivity, specificity]))
    return 12 * (prevalence * sensitivity + (1 - prevalence) * (1 - specificity))


def portfolio(
    external_auc: float, external_side: float, development_auc: float, prospective_auc: float
) -> dict[str, bool]:
    probabilities(np.array([external_auc, external_side, development_auc, prospective_auc]))
    return {
        "discrimination": external_auc >= 0.85,
        "attribution": external_side >= 0.80,
        "stability": prospective_auc + 0.05 >= development_auc,
    }


def clinical_difference(model: float, reader: float) -> bool:
    probabilities(np.array([model, reader]))
    return model >= reader + 0.035
