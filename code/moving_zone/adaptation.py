from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .anatomy import SPACING
from .objectives import entropy, label_free
from .windows import Context, Fields, Mapper


@dataclass(frozen=True)
class Budget:
    steps: int = 12
    rate: float = 0.0001
    style_sd: float = 0.08
    registration_mm: float = 1.0


def scanner(context: Context, sd: float) -> Context:
    x = context.image
    params = torch.randn((2, x.size(0), 4, 1, 1, 1), device=x.device) * sd
    shifted = x[:, :4] * params[0].exp() + params[1] * x[:, 4:5]
    return context._replace(image=torch.cat([shifted, x[:, 4:]], 1))


def translate(zone: Tensor, offset_mm: Tensor) -> Tensor:
    b, _, d, h, w = zone.shape
    affine = torch.eye(3, 4, device=zone.device).repeat(b, 1, 1)
    scale = zone.new_tensor([d, h, w]) * zone.new_tensor(SPACING)
    affine[:, :, 3] = (-2 * offset_mm / scale).flip(1)
    grid = F.affine_grid(affine, list(zone.size()), align_corners=False)
    return F.grid_sample(zone, grid, align_corners=False)


def registration(context: Context, radius: float) -> Context:
    image = context.image
    offsets = image.new_empty((image.size(0), 3)).uniform_(-radius, radius)
    zone = translate(image[:, 5:6], offsets)
    return context._replace(image=torch.cat([image[:, :5], zone], 1))


def adapt(source: Mapper, visit: Context, budget: Budget) -> tuple[Mapper, list[float]]:
    if visit.image.size(0) != 1:
        raise ValueError("adaptation requires one visit")
    if budget.steps < 0 or min(budget.style_sd, budget.registration_mm) < 0 or budget.rate <= 0:
        raise ValueError("invalid budget")
    model = deepcopy(source).eval().requires_grad_(False)
    if not budget.steps:
        return model, []
    if model.adapter is None:
        raise ValueError("no adapter")
    model.adapter.requires_grad_(True)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm3d):
            m.train()
    optimizer = torch.optim.Adam(model.adapter.parameters(), lr=budget.rate)
    trace = []
    for _ in range(budget.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = label_free(
            model(visit),
            model(scanner(visit, budget.style_sd)),
            model(registration(visit, budget.registration_mm)),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("invalid adaptation objective")
        torch.autograd.backward([loss])
        optimizer.step()
        trace.append(loss.item())
    return model.eval(), trace


@dataclass(frozen=True)
class Attribution:
    probability: Tensor
    side: Tensor
    indeterminate: Tensor
    reason: Tensor


def attribution(
    fields: Fields, distance: Tensor, temperature: float, q90: float
) -> Attribution:
    if temperature <= 0 or not 0 <= q90 <= 0.694:
        raise ValueError("invalid calibration")
    logits = fields.recurrence / temperature
    near = distance.abs() <= 3
    defer = near & (entropy(logits) > q90)
    side = fields.side.argmax(-1).masked_fill(defer, -1)
    return Attribution(logits.sigmoid(), side, defer, defer.to(torch.int8))
