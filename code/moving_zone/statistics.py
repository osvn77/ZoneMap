from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist
from typing import Callable, NamedTuple

import numpy as np
from scipy.stats import rankdata

from .anatomy import FloatArray, Labels, Mask, binary, finite, probabilities


class Interval(NamedTuple):
    value: float
    lower: float
    upper: float


def aligned(*columns: FloatArray | Mask | Labels) -> int:
    n = len(columns[0])
    if not n or any(c.shape != (n,) for c in columns):
        raise ValueError("expected aligned vectors")
    return n


def wilson(k: int, n: int) -> Interval:
    if n <= 0 or k < 0 or k > n:
        raise ValueError("invalid binomial count")
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    radius = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / scale
    return Interval(p, max(0.0, centre - radius), min(1.0, centre + radius))


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def rates(self) -> dict[str, Interval | None]:
        denominators = {
            "sensitivity": (self.tp, self.tp + self.fn),
            "specificity": (self.tn, self.tn + self.fp),
            "ppv": (self.tp, self.tp + self.fp),
            "npv": (self.tn, self.tn + self.fn),
            "accuracy": (self.tp + self.tn, self.n),
        }
        return {name: wilson(k, n) if n else None for name, (k, n) in denominators.items()}

    def balanced(self) -> float:
        if not self.tp + self.fn or not self.tn + self.fp:
            raise ValueError("both classes required")
        return 0.5 * (self.tp / (self.tp + self.fn) + self.tn / (self.tn + self.fp))

    def benefit(self, pt: float) -> float:
        if not 0 < pt < 1:
            raise ValueError("invalid utility threshold")
        return (self.tp - self.fp * pt / (1 - pt)) / self.n


def confusion(truth: Mask, called: Mask) -> Counts:
    aligned(truth, called)
    actual = binary(truth)
    decision = binary(called)
    return Counts(
        int((actual & decision).sum()),
        int((~actual & decision).sum()),
        int((~actual & ~decision).sum()),
        int((actual & ~decision).sum()),
    )


def auroc(truth: Mask, scores: FloatArray) -> float:
    n = aligned(truth, scores)
    case = binary(truth)
    positives = int(case.sum())
    if positives in (0, n):
        raise ValueError("AUROC requires both classes")
    ranks = rankdata(finite(scores))
    return float(
        (ranks[case].sum() - positives * (positives + 1) / 2) / (positives * (n - positives))
    )


@dataclass(frozen=True)
class Bin:
    lower: float
    upper: float
    n: int
    predicted: float
    observed: float


def calibration_bins(truth: Mask, risk: FloatArray) -> list[Bin]:
    aligned(truth, risk)
    slots = np.minimum((probabilities(risk) * 10).astype(int), 9)
    result = []
    for i in range(10):
        selected = slots == i
        n = int(selected.sum())
        if n:
            result.append(
                Bin(
                    i / 10,
                    (i + 1) / 10,
                    n,
                    float(risk[selected].mean()),
                    float(truth[selected].mean()),
                )
            )
    return result


def ece(truth: Mask, risk: FloatArray) -> float:
    bins = calibration_bins(truth, risk)
    return sum(b.n * abs(b.observed - b.predicted) for b in bins) / len(truth)


def heterogeneity(estimates: FloatArray, variances: FloatArray) -> float:
    n = aligned(estimates, variances)
    if n < 2 or (finite(variances) <= 0).any():
        raise ValueError("need positive site variances")
    weights = 1 / variances
    mean = np.average(finite(estimates), weights=weights)
    q = float(np.sum(weights * (estimates - mean) ** 2))
    return max(0.0, 1 - (n - 1) / q) if q else 0.0


def kappa(first: Labels, second: Labels) -> float:
    n = aligned(first, second)
    values = np.union1d(first, second)
    expected = sum(int((first == v).sum()) * int((second == v).sum()) for v in values) / (n * n)
    if expected == 1:
        raise ValueError("no rating variation")
    observed = float((first == second).mean())
    return (observed - expected) / (1 - expected)


@dataclass(frozen=True)
class Resampled:
    estimate: Interval
    variance: float
    retained: int
    requested: int


def cluster_draws(
    patient: Labels, stat: Callable[[Labels], float], seed: int, repeats: int = 2000
) -> Resampled:
    n = aligned(patient)
    if repeats < 2:
        raise ValueError("insufficient draws")
    keys, counts = np.unique(patient, return_counts=True)
    clusters = np.split(np.argsort(patient, kind="stable"), np.cumsum(counts)[:-1])
    rng = np.random.default_rng(seed)
    point = stat(np.arange(n))
    if not np.isfinite(point):
        raise ValueError("undefined point estimate")
    values = []
    for _ in range(repeats):
        draw = rng.integers(len(keys), size=len(keys))
        indices = np.concatenate([clusters[i] for i in draw])
        x = stat(indices)
        if np.isfinite(x):
            values.append(x)
    if len(values) < 2:
        raise ValueError("insufficient valid draws")
    lower, upper = np.quantile(values, [0.025, 0.975])
    return Resampled(
        Interval(point, float(lower), float(upper)),
        float(np.var(values, ddof=1)),
        len(values),
        repeats,
    )


def clustered_auc(
    patient: Labels,
    y: Mask,
    score: FloatArray,
    seed: int,
    repeats: int = 2000,
    other: FloatArray | None = None,
) -> Resampled:
    aligned(patient, y, score)
    if other is not None:
        aligned(patient, other)

    def statistic(i: Labels) -> float:
        if y[i].all() or not y[i].any():
            return float("nan")
        value = auroc(y[i], score[i])
        return value if other is None else value - auroc(y[i], other[i])

    return cluster_draws(patient, statistic, seed, repeats)


def clustered_side(
    patient: Labels,
    truth: Mask,
    assigned: Mask,
    seed: int,
    repeats: int = 2000,
    other: Mask | None = None,
) -> Resampled:
    aligned(patient, truth, assigned)
    if other is not None:
        aligned(patient, other)

    def statistic(i: Labels) -> float:
        if truth[i].all() or not truth[i].any():
            return float("nan")
        score = confusion(truth[i], assigned[i]).balanced()
        if other is not None:
            score -= confusion(truth[i], other[i]).balanced()
        return score

    return cluster_draws(patient, statistic, seed, repeats)


def agreement_icc(first: FloatArray, second: FloatArray) -> float:
    n = aligned(first, second)
    if n < 2:
        raise ValueError("need repeated observations")
    x = np.column_stack((finite(first), finite(second)))
    rows = x.mean(axis=1, keepdims=True)
    cols = x.mean(axis=0, keepdims=True)
    grand = x.mean()
    subject = 2 * np.sum((rows - grand) ** 2) / (n - 1)
    reader = n * np.sum((cols - grand) ** 2)
    noise = np.sum((x - rows - cols + grand) ** 2) / (n - 1)
    denominator = subject + noise + 2 * (reader - noise) / n
    if denominator == 0:
        raise ValueError("no variation")
    return float((subject - noise) / denominator)
