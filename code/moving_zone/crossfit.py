from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from scipy.special import expit

from .anatomy import FloatArray, Labels, Mask, probabilities
from .fitting import Settings, set_seed, train
from .operating import Lock, calibrate, decision_curve, visits
from .records import Entry, exclusions, folds, manifest, partition, screen
from .statistics import (
    aligned,
    auroc,
    calibration_bins,
    clustered_auc,
    clustered_side,
    confusion,
    ece,
)
from .validation import Observations, collect, groups, intervals


@dataclass(frozen=True)
class HeldOut:
    data: Observations
    risk: FloatArray
    flagged: Mask
    fold: Labels

    def __post_init__(self) -> None:
        aligned(self.data.patient, self.risk, self.flagged, self.fold)
        probabilities(self.risk)
        if not np.isin(self.fold, np.arange(5)).all():
            raise ValueError("unknown fold")

    def select(self, index: Mask) -> "HeldOut":
        return HeldOut(
            self.data.subset(index), self.risk[index], self.flagged[index], self.fold[index]
        )


def locked_rows(o: Observations, lock: Lock, fold: int) -> HeldOut:
    risk = expit(o.logits.astype(float) / lock.temperature)
    return HeldOut(
        o, risk, risk >= lock.cut.threshold, np.full(len(risk), fold, dtype=np.int64)
    )


def pool(parts: Sequence[HeldOut], expected: dict[int, int]) -> HeldOut:
    if len(parts) != 5:
        raise ValueError("all five development folds required")
    included: set[int] = set()
    seen: set[int] = set()
    for part in parts:
        ids = set(part.data.patient.tolist())
        indices = np.unique(part.fold)
        if len(indices) != 1 or int(indices[0]) in seen:
            raise ValueError("invalid fold sequence")
        index = int(indices[0])
        if ids & included:
            raise ValueError("overlapping evaluation patients")
        if any(expected.get(p) != index for p in ids):
            raise ValueError("allocation drift")
        pairs = np.column_stack([part.data.patient, part.data.visit])
        _, counts = np.unique(pairs, axis=0, return_counts=True)
        if (counts != 12).any():
            raise ValueError("incomplete sector grid")
        seen.add(index)
        included.update(ids)
    if included != set(expected):
        raise ValueError("incomplete development coverage")
    records = Observations(
        *(
            np.concatenate([getattr(p.data, f.name) for p in parts])
            for f in fields(Observations)
        )
    )
    return HeldOut(
        records,
        np.concatenate([p.risk for p in parts]),
        np.concatenate([p.flagged for p in parts]),
        np.concatenate([p.fold for p in parts]),
    )


def pooled_summary(part: HeldOut, seed: int, repeats: int = 2000) -> dict[str, Any]:
    o = part.data
    level = visits(o.patient, o.visit, o.y, part.risk)
    matrix = confusion(o.y, part.flagged)
    assigned = o.assigned()
    result: dict[str, Any] = {
        "participants": len(np.unique(o.patient)),
        "visits": len(level.outcome),
        "sectors": len(o.y),
        "detection": matrix.rates(),
        "ece": ece(o.y, part.risk),
        "calibration": [asdict(b) for b in calibration_bins(o.y, part.risk)],
        "flags_per_visit": float(part.flagged.sum() / len(level.outcome)),
        "curves": [asdict(d) for d in decision_curve(level)],
        "abstentions": int((o.decision < 0).sum()),
        "assigned": int(assigned.sum()),
        "intervals": intervals(o, part.risk, seed, repeats),
    }
    if assigned.any():
        result["attribution"] = confusion(
            o.truth[assigned] == 1, o.decision[assigned] == 1
        ).rates()
    return result


def matched(first: HeldOut, second: HeldOut) -> None:
    for key in ("patient", "visit", "site", "truth", "y"):
        if not np.array_equal(getattr(first.data, key), getattr(second.data, key)):
            raise ValueError("unpaired observations")
    if not np.array_equal(first.fold, second.fold):
        raise ValueError("unmatched splits")


def comparison(
    first: HeldOut, second: HeldOut, seed: int, repeats: int = 2000
) -> dict[str, Any]:
    matched(first, second)
    a = first.data
    b = second.data
    index = a.assigned() & b.assigned()
    result: dict[str, Any] = {
        "auroc_delta": asdict(
            clustered_auc(a.patient, a.y, first.risk, seed, repeats, second.risk)
        ),
        "paired_assignments": int(index.sum()),
        "only_first": int((a.assigned() & ~b.assigned()).sum()),
        "only_second": int((~a.assigned() & b.assigned()).sum()),
    }
    if len(np.unique(a.truth[index])) == 2:
        result["balanced_delta"] = asdict(
            clustered_side(
                a.patient[index],
                a.truth[index] == 1,
                a.decision[index] == 1,
                seed,
                repeats,
                b.decision[index] == 1,
            )
        )
    return result


def run_fold(root: Path, state: Path, rows: list[Entry], s: Settings) -> tuple[HeldOut, Lock]:
    split = partition(rows, s.seed, s.fold)
    if state.exists():
        raise FileExistsError("existing fold state")
    train(root, state, s)
    saved = torch.load(state, weights_only=True, map_location="cpu")
    if saved["settings"] != asdict(s):
        raise ValueError("incorrect model settings")
    set_seed(s.seed)
    model = s.model().to(s.device)
    model.load_state_dict(saved["model"])
    inner, _ = screen(root, split.calibration)
    outer, _ = screen(root, split.holdout)
    fit = collect(model, root, inner, s.budget(), None)
    lock = calibrate(fit.patient, fit.visit, fit.y, fit.logits)
    test = collect(model, root, outer, s.budget(), lock)
    return locked_rows(test, lock, s.fold), lock


def experiment(root: Path, folder: Path, options: Settings) -> dict[str, Any]:
    rows = manifest(root / "index.csv")
    complete, missing = screen(root, [r for r in rows if r.cohort == "development"])
    expected = folds(rows, options.seed)
    available = {entry.patient for entry in complete}
    models = [folder / f"fold_{i}.pt" for i in range(5)]
    if any(p.exists() for p in models):
        raise FileExistsError("choose an empty fold directory")
    parts = []
    locks = []
    for i, path in enumerate(models):
        part, lock = run_fold(root, path, rows, replace(options, fold=i))
        parts.append(part)
        locks.append(asdict(lock))
    combined = pool(parts, {p: k for p, k in expected.items() if p in available})
    result = pooled_summary(combined, options.seed)
    result["locks"] = locks
    result["excluded_visits"] = len(missing)
    result["exclusion_reasons"] = exclusions(missing)
    result["per_fold"] = [
        {
            "fold": int(p.fold[0]),
            "participants": len(np.unique(p.data.patient)),
            "auroc": auroc(p.data.y, p.risk) if len(np.unique(p.data.y)) == 2 else None,
        }
        for p in parts
    ]
    return result


@dataclass(frozen=True)
class Strata:
    grade: Labels
    modality: Labels
    location: Labels
    volume_group: Labels
    vendor: Labels
    field_strength: Labels
    protocol: Labels


def equity(o: Observations, lock: Lock, strata: Strata) -> dict[str, Any]:
    risk = expit(o.logits / lock.temperature)
    result = {"site": groups(o, risk, lock.cut.threshold, o.site)}
    for f in fields(strata):
        labels = getattr(strata, f.name)
        aligned(o.patient, labels)
        if np.any(labels < 0):
            raise ValueError("missing subgroup assignment")
        result[f.name] = groups(o, risk, lock.cut.threshold, labels)
    return result
