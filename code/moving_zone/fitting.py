import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .adaptation import Budget
from .intake import content_digest
from .objectives import supervision
from .records import Series, Visit, manifest, partition, screen
from .windows import Context, Mapper, Shape


@dataclass(frozen=True)
class Settings:
    seed: int
    epochs: int
    batch: int
    lr: float
    weight_decay: float
    adaptation_lr: float
    width: int
    heads: int
    depth: int
    window: Shape
    variant: str
    fold: int
    device: str
    amp: bool
    registration_mm: float
    style_sd: float
    loss_weights: tuple[float, float, float]
    steps: int

    def model(self) -> Mapper:
        return Mapper(self.width, self.heads, self.depth, self.window, self.variant)

    def budget(self) -> Budget:
        return Budget(self.steps, self.adaptation_lr, self.style_sd, self.registration_mm)


def settings(path: Path, overrides: list[str]) -> Settings:
    cfg = OmegaConf.load(path)
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    values = OmegaConf.to_container(cfg.engineering, resolve=True)
    if not isinstance(values, dict):
        raise ValueError("expected mapping")
    options = {str(k): v for k, v in values.items()}
    for field in ("window", "loss_weights"):
        options[field] = tuple(options[field])
    s = Settings(**options, steps=int(cfg.protocol.steps))
    if s.steps not in (0, 8, 12, 20) or s.variant == "supervised" and s.steps != 0:
        raise ValueError("invalid adaptation setting")
    if min(s.epochs, s.batch, s.lr, s.adaptation_lr) <= 0 or s.weight_decay < 0:
        raise ValueError("invalid optimizer setting")
    if len(s.window) != 3 or len(s.loss_weights) != 3 or min(s.loss_weights) <= 0:
        raise ValueError("invalid shapes or weights")
    return s


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def move(v: Visit, device: torch.device) -> Visit:
    return Visit(*(x.to(device) for x in v))


def update(model: nn.Module, optimizer: torch.optim.Optimizer, v: Visit, s: Settings) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(v.image.device.type, enabled=s.amp, dtype=torch.bfloat16):
        out = model(Context(v.image, v.sectors, v.history))
        terms = supervision(out, v.recurrence, v.side, v.outline)
        loss = terms.total(s.loss_weights)
    if not torch.isfinite(loss):
        raise FloatingPointError("invalid training objective")
    torch.autograd.backward([loss])
    torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def atomic(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(state, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save(
    path: Path,
    model: Mapper,
    opt: torch.optim.Optimizer,
    s: Settings,
    epoch: int,
    digest: str | None = None,
) -> None:
    name, keys, pos, has_gauss, cached = np.random.get_state(legacy=True)
    atomic(
        path,
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "settings": asdict(s),
            "epoch": epoch,
            "input_digest": digest,
            "torch": torch.get_rng_state(),
            "random": random.getstate(),
            "numpy": (name, np.asarray(keys).tolist(), pos, has_gauss, cached),
            "gpu": torch.cuda.get_rng_state() if s.device == "cuda" else None,
        },
    )


def restore(
    path: Path,
    model: Mapper,
    opt: torch.optim.Optimizer,
    s: Settings,
    digest: str | None = None,
) -> int:
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = asdict(s)
    if state["input_digest"] != digest:
        raise ValueError("input changed")
    saved = state["settings"]
    if any(saved[k] != v for k, v in expected.items() if k != "epochs"):
        raise ValueError("settings mismatch")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch"])
    random.setstate(state["random"])
    name, keys, pos, flag, cache = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, flag, cache))
    if state["gpu"] is not None:
        torch.cuda.set_rng_state(state["gpu"])
    return int(state["epoch"])


def train(root: Path, path: Path, s: Settings, resume: bool = False) -> list[float]:
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(s.device)
    if device.type == "cuda":
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        set_seed(s.seed)
        rows = manifest(root / "index.csv")
        groups = partition(rows, s.seed, s.fold)
        pool = groups.training
        if s.variant == "supervised":
            partner = [r for r in rows if r.cohort == "partner"]
            if len(partner) * 12 != 4200:
                raise ValueError("partner data must supply 4200 annotated sectors")
            pool += partner
        digest = content_digest(root, pool + groups.calibration + groups.holdout)
        eligible, flagged = screen(root, pool)
        if any(row.cohort == "partner" for row in flagged):
            raise ValueError("incomplete partner annotation")
        if not eligible:
            raise ValueError("no complete visits")
        data = Series(root, eligible)
        sampler: DistributedSampler[Visit] = DistributedSampler(
            data, num_replicas=world, rank=rank, seed=s.seed
        )
        batches = DataLoader(data, batch_size=s.batch, sampler=sampler)
        net = s.model().to(device)
        runner: nn.Module = (
            DistributedDataParallel(net, device_ids=[local] if device.type == "cuda" else None)
            if world > 1
            else net
        )
        opt = torch.optim.AdamW(net.parameters(), lr=s.lr, weight_decay=s.weight_decay)
        start = restore(path, net, opt, s, digest) if resume else 0
        losses = []
        for epoch in range(start, s.epochs):
            sampler.set_epoch(epoch)
            for v in batches:
                losses.append(update(runner, opt, move(v, device), s))
            if rank == 0:
                save(path, net, opt, s, epoch + 1, digest)
        return losses
    finally:
        if world > 1:
            dist.destroy_process_group()
