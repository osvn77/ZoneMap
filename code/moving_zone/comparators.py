from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .anatomy import FloatArray, Mask, finite
from .statistics import aligned


def velocity(months: FloatArray, psa: FloatArray, cutoff: float) -> float:
    aligned(months, psa)
    available = finite(months) <= cutoff
    times = months[available] / 12
    values = finite(psa[available])
    if len(np.unique(times)) < 2 or (values < 0).any():
        raise ValueError("invalid PSA history")
    centred = times - times.mean()
    return float(centred @ values / (centred @ centred))


def psa_density(psa: FloatArray, volume: FloatArray) -> FloatArray:
    aligned(psa, volume)
    if (finite(volume) <= 0).any() or (finite(psa) < 0).any():
        raise ValueError("invalid density inputs")
    return psa / volume


def reader_design(
    density: FloatArray, slope: FloatArray, consensus: FloatArray | None = None
) -> FloatArray:
    aligned(density, slope)
    columns = [finite(density), finite(slope)]
    if consensus is not None:
        aligned(consensus, density)
        if not np.isin(consensus, [1, 2, 3, 4, 5]).all():
            raise ValueError("invalid consensus category")
        columns.append(consensus)
    return np.column_stack(columns)


@dataclass(frozen=True)
class ClinicalFit:
    location: FloatArray
    scale: FloatArray
    beta: FloatArray

    def logits(self, design: FloatArray) -> FloatArray:
        if design.ndim != 2 or design.shape[1] != len(self.location):
            raise ValueError("inconsistent clinical columns")
        standard = (finite(design) - self.location) / self.scale
        return np.asarray(standard @ self.beta[1:] + self.beta[0], dtype=float)


def logistic(design: FloatArray, y: Mask, ridge: float = 0.0001) -> ClinicalFit:
    if design.ndim != 2 or y.shape != (design.shape[0],) or ridge < 0:
        raise ValueError("invalid design")
    if not y.any() or y.all():
        raise ValueError("one outcome")
    location = finite(design).mean(0)
    scale = design.std(0)
    scale[scale == 0] = 1
    x = np.column_stack((np.ones(len(y)), (design - location) / scale))

    def objective(beta: FloatArray) -> tuple[float, FloatArray]:
        logits = x @ beta
        penalty = beta.copy()
        penalty[0] = 0
        loss = np.mean(np.logaddexp(0.0, logits) - y * logits) + ridge * (penalty @ penalty) / 2
        gradient = x.T @ (expit(logits) - y) / len(y) + ridge * penalty
        return float(loss), gradient

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ArithmeticError("clinical fit failed")
    return ClinicalFit(location, scale, result.x)
