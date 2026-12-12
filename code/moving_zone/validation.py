from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import expit
from torch.utils.data import DataLoader

from .adaptation import Budget, adapt, attribution
from .anatomy import FloatArray, Labels, Mask, probabilities
from .fitting import Settings, move, set_seed
from .intake import content_digest
from .operating import Lock, calibrate, decision_curve, visits
from .records import Entry, Series, exclusions, manifest, partition, screen
from .statistics import (
    aligned,
    auroc,
    calibration_bins,
    clustered_auc,
    clustered_side,
    confusion,
    ece,
    heterogeneity,
)
from .windows import Context, Mapper


@dataclass(frozen=True)
class Observations:
    patient: Labels
    visit: Labels
    site: Labels
    y: Mask
    truth: Labels
    logits: FloatArray
    decision: Labels
    distance: FloatArray

    def __post_init__(self) -> None:
        aligned(*(getattr(self, f.name) for f in fields(self)))
        if not np.isfinite(self.logits).all() or not np.isfinite(self.distance).all():
            raise ValueError("nonfinite score")
        if (
            not np.isin(self.truth, [-1, 0, 1]).all()
            or not np.isin(self.decision, [-1, 0, 1]).all()
        ):
            raise ValueError("invalid side")

    def subset(self, index: Mask) -> "Observations":
        return Observations(*(getattr(self, f.name)[index] for f in fields(self)))

    def known(self) -> Mask:
        return self.y & (self.truth >= 0)

    def assigned(self) -> Mask:
        return self.known() & (self.decision >= 0)


def collect(
    net: Mapper, root: Path, entries: list[Entry], budget: Budget, lock: Lock | None
) -> Observations:
    if not entries or any(e.cohort in ("pilot", "partner") for e in entries):
        raise ValueError("ineligible evaluation cohort")
    rows = []
    device = next(net.parameters()).device
    for item in DataLoader(Series(root, entries), batch_size=1):
        v = move(item, device)
        context = Context(v.image, v.sectors, v.history)
        local, _ = adapt(net, context, budget)
        with torch.no_grad():
            out = local(context)
            if lock is None:
                decision = out.side.argmax(-1)
            else:
                decision = attribution(out, v.distances, lock.temperature, lock.entropy90).side
            rows.append(
                (
                    v.patient.expand(12),
                    v.visit.expand(12),
                    v.site.expand(12),
                    v.recurrence.bool(),
                    v.side,
                    out.recurrence,
                    decision,
                    v.distances,
                )
            )
    columns = [
        torch.cat([x.flatten() for x in group]).cpu().numpy()
        for group in zip(*rows, strict=True)
    ]
    return Observations(*columns)


def describe(o: Observations, risk: FloatArray, threshold: float) -> dict[str, Any]:
    aligned(o.y, risk)
    called = probabilities(risk) >= threshold
    matrix = confusion(o.y, called)
    valid = o.assigned()
    side = confusion(o.truth[valid] == 1, o.decision[valid] == 1) if valid.any() else None
    estimates: dict[str, Any] = {
        "sectors": len(o.y),
        "patients": len(np.unique(o.patient)),
        "positive": int(o.y.sum()),
        "counts": asdict(matrix),
        "rates": matrix.rates(),
        "ece": ece(o.y, risk),
        "abstentions": int((o.decision < 0).sum()),
        "known": int(o.known().sum()),
        "assigned": int(valid.sum()),
    }
    if o.y.any() and not o.y.all():
        estimates["auroc"] = auroc(o.y, risk)
    if side is not None:
        estimates["side_rates"] = side.rates()
        if len(np.unique(o.truth[valid])) == 2:
            estimates["balanced_accuracy"] = side.balanced()
    return estimates


def groups(
    o: Observations, risk: FloatArray, threshold: float, labels: Labels
) -> dict[str, dict[str, Any]]:
    aligned(o.y, risk, labels)
    return {
        str(k): describe(o.subset(labels == k), risk[labels == k], threshold)
        for k in np.unique(labels)
    }


def intervals(o: Observations, risk: FloatArray, seed: int, repeats: int) -> dict[str, Any]:
    metrics = {}
    if len(np.unique(o.y)) == 2:
        metrics["auroc"] = asdict(clustered_auc(o.patient, o.y, risk, seed, repeats))
    i = o.assigned()
    if len(np.unique(o.truth[i])) == 2:
        metrics["balanced_accuracy"] = asdict(
            clustered_side(o.patient[i], o.truth[i] == 1, o.decision[i] == 1, seed, repeats)
        )
    return metrics


def report(o: Observations, lock: Lock, seed: int, repeats: int = 2000) -> dict[str, Any]:
    risk = expit(o.logits / lock.temperature)
    threshold = lock.cut.threshold
    result = describe(o, risk, threshold)
    result["lock"] = asdict(lock)
    result["intervals"] = intervals(o, risk, seed, repeats)
    result["calibration"] = [asdict(b) for b in calibration_bins(o.y, risk)]
    level = visits(o.patient, o.visit, o.y, risk)
    result["flags_per_visit"] = float((risk >= threshold).sum() / len(level.outcome))
    result["decision_curve"] = [asdict(u) for u in decision_curve(level)]
    sites = groups(o, risk, threshold, o.site)
    for site in np.unique(o.site):
        i = o.site == site
        sites[str(site)]["intervals"] = intervals(o.subset(i), risk[i], seed, repeats)
    result["sites"] = sites
    variability = {}
    for metric in ("auroc", "balanced_accuracy"):
        usable = [
            site
            for site in sites.values()
            if metric in site["intervals"] and site["intervals"][metric]["variance"] > 0
        ]
        if len(usable) > 1:
            variability[metric] = heterogeneity(
                np.array([r[metric] for r in usable]),
                np.array([r["intervals"][metric]["variance"] for r in usable]),
            )
    result["i_squared"] = variability
    return result


def evaluate(root: Path, path: Path, cohort: str) -> dict[str, Any]:
    if cohort not in ("development", "external", "silent"):
        raise ValueError("invalid endpoint cohort")
    state = torch.load(path, map_location="cpu", weights_only=True)
    s = Settings(**state["settings"])
    set_seed(s.seed)
    net = s.model().to(s.device)
    net.load_state_dict(state["model"])
    rows = manifest(root / "index.csv")
    split = partition(rows, s.seed, s.fold)
    training_domain = [
        r
        for r in rows
        if r.cohort == "development" or s.variant == "supervised" and r.cohort == "partner"
    ]
    if content_digest(root, training_domain) != state["input_digest"]:
        raise ValueError("development data changed")
    inner, excluded = screen(root, split.calibration)
    calibration = collect(net, root, inner, s.budget(), None)
    lock = calibrate(calibration.patient, calibration.visit, calibration.y, calibration.logits)
    pool = split.holdout if cohort == "development" else [r for r in rows if r.cohort == cohort]
    complete, missing = screen(root, pool)
    out = collect(net, root, complete, s.budget(), lock)
    result = report(out, lock, s.seed)
    result.update(
        {
            "cohort": cohort,
            "fold": s.fold,
            "excluded_visits": len(missing),
            "exclusion_reasons": exclusions(missing),
            "inner_exclusions": exclusions(excluded),
            "steps": s.steps,
        }
    )
    return result
