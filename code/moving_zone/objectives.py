from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .windows import Fields


class Losses(NamedTuple):
    recurrence: Tensor
    side: Tensor
    dice: Tensor

    def total(self, weights: tuple[float, float, float]) -> Tensor:
        return torch.stack(self).dot(self.recurrence.new_tensor(weights))


def supervision(fields: Fields, y: Tensor, side: Tensor, outline: Tensor) -> Losses:
    bce = F.binary_cross_entropy_with_logits(fields.recurrence, y)
    valid = (side >= 0) & y.bool()
    terms = F.cross_entropy(
        fields.side.transpose(1, 2), side, ignore_index=-1, reduction="none"
    )
    ce = (terms * valid).sum() / valid.sum().clamp_min(1)
    mask = fields.outline.sigmoid().flatten(1)
    target = outline.flatten(1)
    dice = (2 * (mask * target).sum(1) + 1e-6) / (mask.sum(1) + target.sum(1) + 1e-6)
    return Losses(bce, ce, 1 - dice.mean())


def entropy(logits: Tensor) -> Tensor:
    return F.softplus(logits) - logits * logits.sigmoid()


def consistency(a: Fields, b: Fields) -> Tensor:
    risk = F.mse_loss(a.recurrence.sigmoid(), b.recurrence.sigmoid())
    position = F.mse_loss(a.side.softmax(-1), b.side.softmax(-1))
    return risk + position


def label_free(base: Fields, style: Fields, shift: Fields) -> Tensor:
    return entropy(base.recurrence).mean() + consistency(base, style) + consistency(base, shift)
