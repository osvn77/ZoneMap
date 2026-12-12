from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any, Sequence

import numpy as np

from .anatomy import FloatArray, Labels, Mask, finite, probabilities
from .stability import reader_strata
from .statistics import aligned, clustered_side, confusion, kappa


@dataclass(frozen=True)
class Panel:
    participants: Labels
    visits: Labels
    sectors: Labels
    reference: Mask
    model: Labels
    probability: FloatArray
    distance: FloatArray
    unaided: Labels
    assisted: Labels
    displayed_first: Mask

    def __post_init__(self) -> None:
        n = aligned(
            self.participants,
            self.visits,
            self.sectors,
            self.reference,
            self.model,
            self.probability,
            self.distance,
        )
        probabilities(self.probability)
        finite(self.distance)
        if not np.isin(self.sectors, np.arange(1, 13)).all():
            raise ValueError("invalid reader sector")
        if not np.isin(self.model, [-1, 0, 1]).all():
            raise ValueError("invalid model call")
        if self.reference.dtype != np.dtype(bool):
            raise ValueError("binary reference required")
        keys = np.stack((self.participants, self.visits, self.sectors), axis=1)
        if len(np.unique(keys, axis=0)) != n:
            raise ValueError("duplicate panel sector")
        for calls in (self.unaided, self.assisted):
            if calls.shape != (4, n) or not np.isin(calls, [0, 1]).all():
                raise ValueError("four complete reader rows required")
        if self.displayed_first.shape != (4, n) or self.displayed_first.dtype != np.dtype(bool):
            raise ValueError("invalid paired sequence")
        orders: dict[tuple[int, int], tuple[bool, ...]] = {}
        for i, (p, v) in enumerate(zip(self.participants, self.visits, strict=True)):
            key = int(p), int(v)
            order = tuple(self.displayed_first[:, i])
            if orders.setdefault(key, order) != order:
                raise ValueError("different order within one encounter")

    @property
    def encounters(self) -> int:
        return len(set(zip(self.participants, self.visits, strict=True)))

    def balance(self) -> list[int]:
        index = np.unique(
            np.stack((self.participants, self.visits), axis=1), axis=0, return_index=True
        )[1]
        return [int(np.count_nonzero(row[index])) for row in self.displayed_first]


def adjudicate(first: Labels, second: Labels, third: Labels) -> Mask:
    aligned(first, second, third)
    if not np.isin(first, [0, 1]).all() or not np.isin(second, [0, 1]).all():
        raise ValueError("invalid primary calls")
    discordant = first != second
    if not np.isin(third[discordant], [0, 1]).all():
        raise ValueError("missing adjudication")
    return np.where(discordant, third, first).astype(bool)


def pairwise(calls: Labels) -> dict[str, float | None]:
    if calls.ndim != 2 or len(calls) < 2:
        raise ValueError("multiple readers required")
    result: dict[str, float | None] = {}
    for i, j in combinations(range(len(calls)), 2):
        key = f"{i+1}-{j+1}"
        if len(np.union1d(calls[i], calls[j])) == 1:
            result[key] = None
        else:
            result[key] = kappa(calls[i], calls[j])
    return result


def majority(calls: Labels, tie: Mask) -> Mask:
    if calls.ndim != 2 or calls.shape[1] != len(tie):
        raise ValueError("unmatched consensus")
    votes = calls.sum(0)
    return np.where(votes * 2 == len(calls), tie, votes * 2 > len(calls)).astype(bool)


def reader_summary(
    panel: Panel, alone: Mask, assisted: Mask, seed: int, repeats: int
) -> dict[str, Any]:
    truth = panel.reference
    valid = panel.model >= 0
    result: dict[str, Any] = {
        "unaided": confusion(truth, alone).balanced(),
        "assisted": confusion(truth, assisted).balanced(),
        "deferred": int((~valid).sum()),
        "paired_gain": asdict(
            clustered_side(panel.participants, truth, assisted, seed, repeats, alone)
        ),
    }
    if (~valid).any():
        result["deferred_reader_correct"] = int((assisted[~valid] == truth[~valid]).sum())
    if len(np.unique(truth[valid])) == 2:
        model = panel.model[valid] == 1
        strata = reader_strata(
            truth[valid],
            alone[valid],
            model,
            assisted[valid],
            panel.probability[valid],
            panel.distance[valid],
        )
        result["overrides"] = {key: asdict(value) for key, value in strata.items()}
        result["gain_over_model"] = asdict(
            clustered_side(
                panel.participants[valid], truth[valid], assisted[valid], seed, repeats, model
            )
        )
    return result


def analyze_panel(
    panel: Panel, unaided_ties: Mask, assisted_ties: Mask, seed: int, repeats: int = 2000
) -> dict[str, Any]:
    alone = majority(panel.unaided, unaided_ties)
    team = majority(panel.assisted, assisted_ties)
    consensus = reader_summary(panel, alone, team, seed, repeats)
    results = []
    for before, after, order in zip(
        panel.unaided, panel.assisted, panel.displayed_first, strict=True
    ):
        row = reader_summary(panel, before == 1, after == 1, seed, repeats)
        for name, chosen in (("displayed_first", order), ("withheld_first", ~order)):
            if len(np.unique(panel.reference[chosen])) == 2:
                without = confusion(panel.reference[chosen], before[chosen] == 1)
                with_map = confusion(panel.reference[chosen], after[chosen] == 1)
                row[name] = with_map.balanced() - without.balanced()
        results.append(row)
    return {
        "visits": panel.encounters,
        "displayed_first_counts": panel.balance(),
        "consensus": consensus,
        "readers": results,
        "agreement_before": pairwise(panel.unaided),
        "agreement_after": pairwise(panel.assisted),
    }


@dataclass(frozen=True)
class Session:
    reader: int
    session: int
    visits: int
    unaided_minutes: float
    assisted_minutes: float

    @property
    def increment(self) -> float:
        return (self.assisted_minutes - self.unaided_minutes) / self.visits


def workload(sessions: Sequence[Session]) -> dict[str, Any]:
    if not sessions:
        raise ValueError("missing timing sessions")
    seen = set()
    times: dict[int, float] = {}
    counts: dict[int, int] = {}
    for s in sessions:
        key = s.reader, s.session
        if key in seen:
            raise ValueError("repeated session")
        seen.add(key)
        if (
            s.visits <= 0
            or min(s.unaided_minutes, s.assisted_minutes) < 0
            or not np.isfinite(s.increment)
        ):
            raise ValueError("invalid timing")
        times[s.reader] = times.get(s.reader, 0.0) + s.increment * s.visits
        counts[s.reader] = counts.get(s.reader, 0) + s.visits
    total = sum(counts.values())
    return {
        "sessions": len(seen),
        "visits": total,
        "average": sum(times.values()) / total,
        "by_reader": {str(k): times[k] / n for k, n in counts.items()},
    }
