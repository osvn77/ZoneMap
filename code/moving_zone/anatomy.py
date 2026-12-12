from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates, zoom
from scipy.spatial import cKDTree

from . import SECTORS

FloatArray = NDArray[np.float64]
Mask = NDArray[np.bool_]
Labels = NDArray[np.int64]
SPACING = (3.0, 0.5, 0.5)


def finite(x: FloatArray) -> FloatArray:
    if not np.isfinite(x).all():
        raise ValueError("nonfinite measurement")
    return x


def probabilities(x: FloatArray) -> FloatArray:
    if np.any((finite(x) < 0) | (x > 1)):
        raise ValueError("outside probability range")
    return x


def binary(x: np.ndarray[tuple[int, ...], np.dtype[np.generic]]) -> Mask:
    if not np.isin(x, [0, 1]).all():
        raise ValueError("expected binary observations")
    return x.astype(bool)


def grid_shape(shape: Sequence[int], spacing: FloatArray) -> tuple[int, ...]:
    if (
        len(shape) != 3
        or min(shape) < 2
        or spacing.shape != (3,)
        or np.any(finite(spacing) <= 0)
    ):
        raise ValueError("invalid image lattice")
    return tuple(
        max(2, round(n * s / t)) for n, s, t in zip(shape, spacing, SPACING, strict=True)
    )


def resample(
    volume: FloatArray, shape: tuple[int, ...], categorical: bool = False
) -> FloatArray:
    if volume.ndim != 3:
        raise ValueError("expected a single 3D volume")
    ratios = np.divide(shape, volume.shape)
    return np.asarray(
        zoom(
            finite(volume),
            ratios,
            order=0 if categorical else 1,
            mode="nearest",
            grid_mode=True,
        ),
        dtype=float,
    )


def propagate(reference: Mask, displacement: FloatArray, spacing: FloatArray) -> Mask:
    if displacement.shape != (3, *reference.shape):
        raise ValueError("displacement needs three components")
    coords = np.indices(reference.shape, dtype=float)
    coords += finite(displacement) / spacing[:, None, None, None]
    return np.asarray(
        map_coordinates(reference, coords, order=0, mode="constant", cval=0), dtype=bool
    )


def normalize(image: FloatArray, coil: FloatArray, prostate: Mask) -> FloatArray:
    if image.shape != coil.shape or coil.shape != prostate.shape:
        raise ValueError("misaligned volumes")
    if not prostate.any() or np.any(finite(coil)[prostate] <= 0):
        raise ValueError("invalid sensitivity field")
    corrected = finite(image)[prostate] / coil[prostate]
    sigma = corrected.std()
    if sigma <= 1e-10:
        raise ValueError("constant sequence")
    out = np.zeros_like(image)
    out[prostate] = (corrected - corrected.mean()) / sigma
    return out


def sector_centres(sectors: Labels, gland: Mask) -> FloatArray:
    if not np.array_equal(sectors > 0, gland) or set(np.unique(sectors[gland])) != set(
        range(1, len(SECTORS) + 1)
    ):
        raise ValueError("all twelve sectors must partition gland")
    return np.stack([np.argwhere(sectors == k).mean(0) for k in range(1, 13)])


def signed_mm(zone: Mask, centres: FloatArray) -> FloatArray:
    if not zone.any() or zone.ndim != 3:
        raise ValueError("empty or invalid zone")
    if (
        centres.ndim != 2
        or centres.shape[1] != 3
        or (finite(centres) < 0).any()
        or (centres > np.array(zone.shape) - 1).any()
    ):
        raise ValueError("centres outside grid")
    padded = np.pad(zone, 1)
    distances = []
    for axis in range(3):
        faces = np.argwhere(np.diff(padded, axis=axis)).astype(float) - 1
        faces[:, axis] += 0.5
        tree = cKDTree(faces * SPACING)
        radius = np.linalg.norm(SPACING) / 2
        for i, c in enumerate(centres):
            position = c * SPACING
            nearest = tree.query(position)[0]
            candidates = faces[tree.query_ball_point(position, nearest + radius)]
            delta = np.abs(candidates - c)
            extent = np.full(3, 0.5)
            extent[axis] = 0
            d = np.linalg.norm(np.maximum(0, delta - extent) * SPACING, axis=1).min()
            if axis == 0:
                distances.append(float(d))
            else:
                distances[i] = min(distances[i], float(d))
    inside = zone[tuple(np.floor(centres + 0.5).astype(int).T)]
    return np.asarray(np.where(inside, -1.0, 1.0) * distances, dtype=float)


def volume_ml(mask: Mask, spacing: Sequence[float] = SPACING) -> float:
    return float(mask.sum() * np.prod(spacing) / 1000)


@dataclass(frozen=True)
class Core:
    sector: int
    grade: int
    length: float
    inside: bool


def reference_labels(cores: Sequence[Core], whole_mount: bool = False) -> tuple[Mask, Labels]:
    if not whole_mount and len(cores) < 12:
        raise ValueError("insufficient cores")
    sides = [set[bool]() for _ in SECTORS]
    for core in cores:
        if (
            core.sector not in range(1, 13)
            or core.grade not in range(6)
            or not np.isfinite(core.length)
            or core.length < 0
        ):
            raise ValueError("invalid pathology")
        if core.grade >= 2 or core.grade == 1 and core.length > 3:
            sides[core.sector - 1].add(core.inside)
    return np.array([bool(s) for s in sides]), np.array(
        [int(next(iter(s))) if len(s) == 1 else -1 for s in sides]
    )


def compartments(centres: FloatArray, zone: Mask) -> Mask:
    if not zone.any():
        raise ValueError("missing anatomy")
    indices = np.floor(finite(centres) + 0.5).astype(int)
    if (indices < 0).any() or (indices >= zone.shape).any():
        raise ValueError("centroid outside volume")
    return np.asarray(zone[tuple(indices.T)], dtype=bool)


def occupied(lesions: Mask, inside: Mask) -> frozenset[bool]:
    if lesions.shape != inside.shape:
        raise ValueError("unpaired sectors")
    return frozenset(bool(v) for v in inside[lesions])


def contraction_series(zones: Sequence[Mask]) -> FloatArray:
    if not zones or not zones[0].any():
        raise ValueError("empty baseline")
    for previous, current in zip(zones, zones[1:]):
        if (
            current.shape != previous.shape
            or (current & ~zones[0]).any()
            or current.sum() > previous.sum()
        ):
            raise ValueError("contraction assumption violated")
    return np.array([z.sum() / zones[0].sum() for z in zones])


def misattribution(initial: Mask, current: Mask, lesions: Mask, rho: FloatArray) -> float:
    if not initial.shape == current.shape == lesions.shape == rho.shape:
        raise ValueError("unpaired risk")
    if (current & ~initial).any():
        raise ValueError("expansion")
    denominator = probabilities(rho)[lesions & initial].sum()
    if denominator == 0:
        raise ValueError("undefined zone risk")
    return float(rho[initial & ~current].sum() / denominator)


@dataclass(frozen=True)
class Gains:
    detection: float
    correction: float

    @property
    def correction_wins(self) -> bool:
        return self.correction > self.detection


def compare_gains(a: float, m: float, da: float, dm: float) -> Gains:
    probabilities(np.array([a, m, da, dm, a + da, m - dm]))
    return Gains(100 * da * (1 - m), 100 * a * dm)


def bayes_defer(p: FloatArray, cost: float = 0.35) -> Mask:
    if not 0 < cost < 0.5:
        raise ValueError("invalid deferral cost")
    return (probabilities(p) > cost) & (p < 1 - cost)


def band_audit(
    actual: Mask, estimated: Mask, distance: FloatArray, refused: Mask, epsilon: float
) -> dict[str, int]:
    if epsilon < 0 or not actual.shape == estimated.shape == distance.shape == refused.shape:
        raise ValueError("invalid registration audit")
    wrong = actual != estimated
    near = np.abs(finite(distance)) <= epsilon
    return {
        "beyond_bound": int((wrong & ~near).sum()),
        "uncovered": int((near & ~refused).sum()),
        "assigned_errors": int((wrong & ~refused).sum()),
    }
