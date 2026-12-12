from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import SECTORS

Shape = tuple[int, int, int]


class Fields(NamedTuple):
    recurrence: Tensor
    side: Tensor
    outline: Tensor


class Context(NamedTuple):
    image: Tensor
    sectors: Tensor
    history: Tensor


def cube_tokens(x: Tensor, window: Shape) -> Tensor:
    b, d, h, w, c = x.shape
    z, y, t = window
    return (
        x.reshape(b, d // z, z, h // y, y, w // t, t, c)
        .permute(0, 1, 3, 5, 2, 4, 6, 7)
        .reshape(-1, z * y * t, c)
    )


def stitch(tokens: Tensor, window: Shape, shape: Shape) -> Tensor:
    d, h, w = shape
    z, y, t = window
    c = tokens.size(-1)
    return (
        tokens.reshape(-1, d // z, h // y, w // t, z, y, t, c)
        .permute(0, 1, 4, 2, 5, 3, 6, 7)
        .reshape(-1, d, h, w, c)
    )


class LocalAttention(nn.Module):
    def __init__(self, width: int, heads: int, window: Shape, shift: bool) -> None:
        super().__init__()
        self.window = window
        self.offset = tuple(n // 2 if shift else 0 for n in window)
        self.norm = nn.LayerNorm(width)
        self.mix = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        )
        self.position = nn.Parameter(
            torch.randn(1, window[0] * window[1] * window[2], width) * 0.02
        )

    def forward(self, x: Tensor, gland: Tensor) -> Tensor:
        _, d, h, w, _ = x.shape
        pad = []
        for length, n, before in zip(
            (w, h, d), self.window[::-1], self.offset[::-1], strict=True
        ):
            pad.extend([before, (-(length + before)) % n])
        padded = F.pad(x, [0, 0, *pad])
        mask = F.pad(gland, pad)
        valid = cube_tokens(mask.unsqueeze(-1), self.window).squeeze(-1).bool()
        packed = cube_tokens(padded, self.window)
        keep = valid.any(-1)
        active = packed[keep]
        keys = self.norm(active) + self.position
        attended = self.mix(
            keys, keys, keys, key_padding_mask=~valid[keep], need_weights=False
        )[0]
        residual = active + attended
        updated = torch.zeros_like(packed)
        updated[keep] = (residual + self.mlp(residual)) * valid[keep].unsqueeze(-1)
        a, b, c = self.offset
        out = stitch(updated, self.window, (padded.size(1), padded.size(2), padded.size(3)))
        return out[:, a : a + d, b : b + h, c : c + w]


def sector_pool(features: Tensor, atlas: Tensor) -> Tensor:
    b, c = features.shape[:2]
    indices = atlas.flatten(1)
    weights = features.flatten(2).transpose(1, 2)
    totals = features.new_zeros(b, 13, c)
    counts = features.new_zeros(b, 13)
    counts.scatter_add_(1, indices, torch.ones_like(indices, dtype=features.dtype))
    totals.scatter_add_(1, indices.unsqueeze(-1).expand(-1, -1, c), weights)
    if (counts[:, 1:] == 0).any():
        raise ValueError("sector absent")
    return totals[:, 1:] / counts[:, 1:, None]


class VisitHistory(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.scales = nn.Parameter(torch.randn(4, width) * 0.1)
        self.modality = nn.Embedding(4, width)
        self.impression = nn.Embedding(7, width)
        self.biopsy = nn.Embedding(3, width)
        self.location = nn.Linear(12, width)
        self.identity = nn.Parameter(torch.randn(1, 8, width) * 0.02)

    def forward(self, h: Tensor, fraction: Tensor) -> Tensor:
        numeric = h[:, [0, 1, 2, 4], None] * self.scales
        categories = torch.stack(
            [
                self.modality(h[:, 3].long()),
                self.impression(h[:, 5].long() + 1),
                self.biopsy(h[:, 6].long() + 1),
                self.location(fraction),
            ],
            1,
        )
        return torch.cat([numeric, categories], dim=1) + self.identity


class Adapter(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        size = round((400000 - width) / (2 * width + 1))
        self.up = nn.Linear(width, size)
        self.down = nn.Linear(size, width)

    def forward(self, x: Tensor) -> Tensor:
        residual: Tensor = self.down(F.gelu(self.up(x)))
        return x + residual


class Pyramid(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.reduce = nn.Sequential(
            nn.MaxPool3d((1, 2, 2), ceil_mode=True),
            nn.Conv3d(width, hidden, 3, padding=1),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(nn.Conv3d(hidden + width, width, 3, padding=1), nn.GELU())

    def forward(self, x: Tensor) -> Tensor:
        low = self.reduce(x)
        full = F.interpolate(low, size=x.shape[-3:], mode="trilinear", align_corners=False)
        merged: Tensor = self.fuse(torch.cat([full, x], dim=1))
        return merged


class Mapper(nn.Module):
    def __init__(
        self,
        width: int = 128,
        heads: int = 4,
        depth: int = 2,
        window: Shape = (2, 4, 4),
        variant: str = "history",
    ) -> None:
        super().__init__()
        if variant not in ("history", "no_history", "slices", "unet", "supervised"):
            raise ValueError("unknown architecture")
        if width < 4 or heads < 1 or width % heads or depth < 1 or min(window) < 1:
            raise ValueError("invalid architecture")
        planar = variant == "slices"
        if planar:
            window = (1, *window[1:])
        kernel = (1 if planar else 3, 3, 3)
        padding = (0 if planar else 1, 1, 1)
        self.stem = nn.Sequential(
            nn.Conv3d(6, width, kernel, (1, 2, 2), padding, bias=False),
            nn.BatchNorm3d(width),
            nn.GELU(),
        )
        self.pyramid = (
            Pyramid(width, round(width * 1.305) if variant == "supervised" else 2 * width)
            if variant in ("unet", "supervised")
            else None
        )
        self.blocks = nn.ModuleList(
            [LocalAttention(width, heads, window, i % 2 == 1) for i in range(depth)]
            if self.pyramid is None
            else []
        )
        self.outline = nn.Conv3d(width, 1, 1)
        self.history = (
            VisitHistory(width) if variant not in ("no_history", "supervised") else None
        )
        self.encoding = nn.Parameter(torch.randn(1, len(SECTORS), width) * 0.02)
        self.geometry = nn.Linear(2, width)
        self.adapter = Adapter(width) if variant != "supervised" else None
        self.decoder = nn.TransformerEncoderLayer(
            width,
            heads,
            width * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def forward(self, context: Context) -> Fields:
        image, atlas, h = context
        encoded = self.stem(image)
        gland = F.max_pool3d(image[:, 4:5], (1, 2, 2), ceil_mode=True)[:, 0] > 0
        if self.pyramid is not None:
            encoded = self.pyramid(encoded)
        else:
            x = encoded.movedim(1, -1)
            for block in self.blocks:
                x = block(x, gland)
            encoded = x.movedim(-1, 1)
        full = F.interpolate(encoded, size=atlas.shape[1:], mode="nearest")
        outline = self.outline(full)
        anatomy = sector_pool(torch.cat([image[:, 5:6], outline.sigmoid()], 1), atlas)
        tokens = sector_pool(full, atlas) + self.geometry(anatomy) + self.encoding
        if self.history is not None:
            tokens = torch.cat([self.history(h, anatomy[:, :, 0]), tokens], 1)
        if self.adapter is not None:
            tokens = self.adapter(tokens)
        fields = self.readout(self.decoder(tokens)[:, -12:])
        return Fields(fields[..., 0], fields[..., 1:], outline)
