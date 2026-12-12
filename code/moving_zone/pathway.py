from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .statistics import Interval, wilson


@dataclass(frozen=True)
class Distribution:
    n: int
    median: float
    first: float
    third: float
    p95: float
    maximum: float


def distribution(values: Iterable[float]) -> Distribution | None:
    x = np.array(list(values), dtype=float)
    if not len(x):
        return None
    if not np.isfinite(x).all():
        raise ValueError("invalid measurement")
    low, median, high, tail = np.quantile(x, [0.25, 0.5, 0.75, 0.95])
    return Distribution(
        len(x), float(median), float(low), float(high), float(tail), float(x.max())
    )


def count_rate(success: int, total: int) -> Interval | None:
    return wilson(success, total) if total else None


@dataclass(frozen=True)
class SilentVisit:
    patient: int
    visit: int
    latency: float | None
    flags: frozenset[int]
    reader: frozenset[int]
    second_read_days: dict[int, float]
    action_days: float | None
    biopsied: bool

    def __post_init__(self) -> None:
        for value in (self.latency, self.action_days, *self.second_read_days.values()):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError("invalid time")
        if self.latency is None and self.flags:
            raise ValueError("unscored visit has flags")
        if not (self.flags | self.reader) <= set(range(1, 13)):
            raise ValueError("invalid sector")
        if not self.second_read_days.keys() <= self.flags:
            raise ValueError("unlinked review")

    @property
    def timely(self) -> bool:
        return self.latency is not None and self.latency <= 300

    @property
    def novel(self) -> frozenset[int]:
        return self.flags - self.reader

    @property
    def reviewed(self) -> int:
        return sum(
            s in self.second_read_days and self.second_read_days[s] <= 7 for s in self.novel
        )


@dataclass(frozen=True)
class Coverage:
    eligible: int
    biopsied: int
    timely: Interval
    latency: Distribution | None
    total_flags: int
    flags_per_visit: float
    flagged_visit: Interval
    redundant: Interval | None
    second_read: Interval | None
    action: Distribution | None


def unique_visits(rows: Sequence["SilentVisit|PilotVisit"]) -> None:
    if not rows or len({(r.patient, r.visit) for r in rows}) != len(rows):
        raise ValueError("empty or duplicated visit list")


def coverage(rows: Sequence[SilentVisit]) -> Coverage:
    unique_visits(rows)
    n = len(rows)
    flags = sum(len(r.flags) for r in rows)
    novel = sum(len(r.novel) for r in rows)
    return Coverage(
        n,
        sum(r.biopsied for r in rows),
        wilson(sum(r.timely for r in rows), n),
        distribution(r.latency for r in rows if r.latency is not None),
        flags,
        flags / n,
        wilson(sum(bool(r.flags) for r in rows), n),
        count_rate(flags - novel, flags),
        count_rate(sum(r.reviewed for r in rows), novel),
        distribution(r.action_days for r in rows if r.action_days is not None),
    )


@dataclass(frozen=True)
class PilotVisit:
    patient: int
    visit: int
    biopsied: bool
    displayed: int
    acted: int
    recurrence_days: float | None
    target_changed: bool
    salvage_changed: bool
    documented_after_display: bool
    recorded_before_result: bool
    extra_cores: int
    extra_minutes: float | None
    action_days: float | None
    false_flag_biopsy: bool
    missed_reason: str | None
    harm_grade: int

    def __post_init__(self) -> None:
        if not 0 <= self.acted <= self.displayed <= 12:
            raise ValueError("invalid alert count")
        if self.harm_grade not in range(6) or self.extra_cores < 0:
            raise ValueError("invalid safety outcome")
        if not self.biopsied and (
            self.extra_cores or self.false_flag_biopsy or self.recurrence_days is not None
        ):
            raise ValueError("missing biopsy")
        if self.false_flag_biopsy and (self.recurrence_days is not None or not self.acted):
            raise ValueError("contradictory false alert")
        for days in (self.recurrence_days, self.action_days):
            if days is not None and (not np.isfinite(days) or days < 0):
                raise ValueError("invalid day count")
        if self.missed_reason is not None and (
            not self.confirmed or not self.missed_reason.strip()
        ):
            raise ValueError("unconfirmed miss")

    @property
    def confirmed(self) -> bool:
        return self.recurrence_days is not None and self.recurrence_days <= 90

    @property
    def changed(self) -> bool:
        return (
            self.biopsied
            and self.documented_after_display
            and self.recorded_before_result
            and (self.target_changed or self.salvage_changed)
        )


@dataclass(frozen=True)
class Average:
    n: int
    mean: float
    lower: float
    upper: float


def mean_interval(values: Iterable[float], seed: int, repeats: int = 2000) -> Average | None:
    x = np.asarray(list(values), dtype=float)
    if not len(x):
        return None
    if not np.isfinite(x).all() or repeats < 2:
        raise ValueError("invalid mean inputs")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (repeats, len(x))).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return Average(len(x), float(x.mean()), float(lo), float(hi))


@dataclass(frozen=True)
class Impact:
    people: int
    visits: int
    biopsied: int
    confirmed: int
    displayed: int
    acted: Interval | None
    changed: Interval | None
    cores: Average | None
    minutes: Average | None
    action: Distribution | None
    false_biopsy: Interval | None
    missed: Interval | None
    reasons: dict[str, int]
    mild: int
    severe: int


def impact(rows: Sequence[PilotVisit], seed: int) -> Impact:
    unique_visits(rows)
    biopsies = [r for r in rows if r.biopsied]
    n = len(biopsies)
    confirmed = sum(r.confirmed for r in biopsies)
    alerts = sum(r.displayed for r in rows)
    reasons = Counter(r.missed_reason for r in rows if r.missed_reason is not None)
    return Impact(
        len({r.patient for r in rows}),
        len(rows),
        n,
        confirmed,
        alerts,
        count_rate(sum(r.acted for r in rows), alerts),
        count_rate(sum(r.changed for r in biopsies), n),
        mean_interval((r.extra_cores for r in biopsies), seed),
        mean_interval((r.extra_minutes for r in rows if r.extra_minutes is not None), seed),
        distribution(r.action_days for r in rows if r.action_days is not None),
        count_rate(sum(r.false_flag_biopsy for r in biopsies), n),
        count_rate(sum(reasons.values()), confirmed),
        dict(reasons),
        sum(r.harm_grade == 1 for r in rows),
        sum(r.harm_grade >= 2 for r in rows),
    )
