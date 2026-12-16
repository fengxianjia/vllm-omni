# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request-scoped load balancing for MiniMax-H3 dense Ulysses attention."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from statistics import median

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from .minimax_h3 import laser_attention

logger = init_logger(__name__)
_WARMUP = 8
_SAMPLES = 24
_PROBES = 4  # The first replay may compile new kernel shapes.
_REUSE = 15
_current: ContextVar[_Request | None] = ContextVar("h3_head_split", default=None)
_Layout = tuple[int, ...]
_QKV = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Plan:
    """Group-local ranks. A helper computes its own rows of the owner's last head."""

    owner: int
    helpers: tuple[int, ...]


def choose_plan(half_times: list[list[int]], heads: int) -> Plan | None:
    """Use equal-work medians. Reject a changing straggler or an overloaded helper."""
    world = len(half_times)
    if world < 2 or heads < 2 or any(min(t) <= 0 for t in half_times):
        return None
    order = sorted(range(world), key=lambda i: sum(half_times[i]))
    owner, helpers = order[-1], order[: world // 2]
    for times in zip(*half_times, strict=True):
        if max(times[i] for i in order[:-1]) >= times[owner]:
            return None
        # Each helper takes 1/world of one additional head.
        if max(times[i] for i in helpers) * (heads * world + 1) >= times[owner] * heads * world:
            return None
    return Plan(owner, tuple(sorted(helpers)))


def _gather(group: dist.ProcessGroup, device: torch.device, row: list[int]) -> list[list[int]]:
    local = torch.tensor(row, dtype=torch.int32, device=device)
    result = local.new_empty(dist.get_world_size(group) * len(row))
    dist.all_gather_into_tensor(result, local, group=group)
    return result.view(-1, len(row)).tolist()


def _mark(device: torch.device):
    event = torch.get_device_module(device).Event(enable_timing=True)
    event.record()
    return event


def _microseconds(ms: float) -> int:
    # Encode invalid observations as a group-wide veto, including zero-duration events.
    return round(ms * 1000) if math.isfinite(ms) and 0 < ms < 2_000_000 else 0


class HeadSplit:
    """Keep one validated plan per pipeline. Never persist a machine's rank assignments."""

    def __init__(self) -> None:
        self.group: dist.ProcessGroup | None = None
        self.shape: _Layout = ()
        self.plan: Plan | None = None
        self.remaining = 0

    @contextmanager
    def request(self) -> Iterator[None]:
        request = _Request(self)
        token = _current.set(request)
        try:
            yield
            request.commit()
        finally:
            _current.reset(token)


class _Request:
    def __init__(self, policy: HeadSplit) -> None:
        self.policy = policy
        self.group: dist.ProcessGroup | None = None
        self.shape: _Layout = ()
        self.plan: Plan | None = None
        self.samples: list[tuple] = []
        self.probes: list[tuple] = []
        self.calls = 0
        self.applied = 0
        self.calibrating = False
        self.reason = "unsupported"

    def start(self, group: dist.ProcessGroup, shape: _Layout, device: torch.device, supported: bool) -> None:
        self.group, self.shape, self.device = group, shape, device
        p = self.policy
        reuse = p.group is group and p.shape == shape and p.remaining > 0
        plan = p.plan if reuse else None
        # One fixed-size handshake before any optional data collective. A mixed
        # cache, shape, capability or plan always leaves the whole group on equal work.
        row = [int(supported), *shape, p.remaining if reuse else 0, plan.owner if plan else -1]
        row.extend(int(plan is not None and i in plan.helpers) for i in range(shape[0]))
        peers = _gather(group, device, row)
        if not supported or any(peer != row for peer in peers):
            p.remaining = 0
            return
        self.calibrating = not reuse
        self.plan = plan
        self.reason = "cached" if reuse else "short"

    def select(self) -> None:
        # Synchronize once for the full sample window, never once per layer.
        self.samples[-1][1].synchronize()
        times = [a.elapsed_time(b) for a, b in self.samples]
        mid = _SAMPLES // 2
        row = [_microseconds(median(part)) for part in (times[:mid], times[mid:])]
        speeds = _gather(self.group, self.device, row)
        self.plan = choose_plan(speeds, self.shape[2])
        self.reason = "probe" if self.plan else "no_headroom"
        if dist.get_rank(self.group) == 0:
            logger.info("H3 split equal-work medians (us)=%s candidate=%s", speeds, self.plan)

    @property
    def measuring(self) -> bool:
        return self.calibrating and self.reason != "verified"

    def decide(self) -> None:
        # All ranks vote once, after checking the same four calls. The last
        # verification call still returns its original equal-work output.
        self.probes[-1][2].synchronize()
        row = [int(all(ok for _, _, _, ok in self.probes))]
        for a, b, c, _ in self.probes[1:]:
            row.extend([_microseconds(a.elapsed_time(b)), _microseconds(b.elapsed_time(c))])
        slowest = list(zip(*_gather(self.group, self.device, row), strict=True))
        gains = [max(x) - max(y) for x, y in zip(slowest[1::2], slowest[2::2], strict=True)]
        if not all(slowest[0]):
            self.reason = "mismatch"
            self.plan = None
        elif any(min(t) <= 0 for t in slowest[1:]) or median(gains) <= 0 or sum(gains) <= 0:
            self.reason = "no_gain"
            self.plan = None
        else:
            self.reason = "verified"
        if dist.get_rank(self.group) == 0:
            logger.info("H3 split probe saved_us=%s exact=%s", gains, all(slowest[0]))

    def commit(self) -> None:
        if self.group is None:
            return
        p = self.policy
        if self.calibrating:
            if self.reason != "verified":
                self.plan = None
            p.group, p.shape, p.plan, p.remaining = self.group, self.shape, self.plan, _REUSE
        elif p.remaining:
            p.remaining -= 1
        logger.info(
            "H3 split rank=%d calls=%d applied=%d decision=%s plan=%s",
            dist.get_rank(self.group),
            self.calls,
            self.applied,
            self.reason,
            self.plan,
        )


def begin_call(
    group: dist.ProcessGroup, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, extra: dict
) -> SplitCall | None:
    request = _current.get()
    if request is None or torch.compiler.is_compiling():
        return None
    from vllm.triton_utils import HAS_TRITON

    world = dist.get_world_size(group)
    if world <= 1:
        return None
    batch, local, heads, dim = q.shape
    valid = extra["valid_kv_length"]
    shape = (world, local, heads // world, dim, valid)
    supported = (
        HAS_TRITON
        and os.environ.get("MINDIE_SD_FA_TYPE") == "ascend_laser_attention"
        and q.device.type == "npu"
        and not torch.is_grad_enabled()
        and batch == 1
        and heads % world == 0
        and heads // world >= 2
        and dim == 128
        and 0 < valid <= world * local
        and extra["laser_input_scale"] == 256
        and all(x.shape == q.shape and x.dtype == torch.bfloat16 and x.device == q.device for x in (q, k, v))
    )
    if request.group is None:
        request.start(group, shape, q.device, supported)
    if request.group is not group or request.shape != shape:
        return None
    request.calls += 1
    if not supported:
        return None
    if request.measuring:
        step = request.calls - _WARMUP
        if step <= 0 or step > _SAMPLES + _PROBES:
            return None
        if step <= _SAMPLES:
            return SplitCall(request)
        if step == _SAMPLES + 1:
            request.select()
    if request.plan is None:
        return None
    return SplitCall(request, (q, k, v))


class SplitCall:
    """One pre-exchange shard, one attention call and its reverse exchange."""

    def __init__(self, request: _Request, source: _QKV | None = None) -> None:
        self.request = request
        self.source = source
        self.patch: tuple[int, torch.Tensor] | None = None
        if source is not None and not request.measuring:
            self._gather_head()

    def _gather_head(self) -> None:
        assert self.source is not None and self.request.plan is not None
        q, k, v = self.source
        world, local, heads, dim, _ = self.request.shape
        column = (self.request.plan.owner + 1) * heads - 1
        packet = torch.stack((k[0, :, column], v[0, :, column]), dim=1)
        kv = packet.new_empty(world * local, 2, dim)
        dist.all_gather_into_tensor(kv, packet, group=self.request.group)
        if dist.get_rank(self.request.group) in self.request.plan.helpers:
            self.column, self.query, self.kv = column, q[:, :, column : column + 1], kv.unsqueeze(0)
        self.source = None

    def compute(
        self, layout: _Layout, forward: Callable, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> torch.Tensor:
        from .minimax_h3_layout import to_wire

        if not self.request.measuring:
            return self._split(layout, forward, q, k, v, scale)
        self.start = _mark(q.device)
        wire = to_wire(laser_attention(forward, q, k, v, scale), layout)
        if self.source is None:
            self.request.samples.append((self.start, _mark(q.device)))
        else:
            self.replay = (layout, forward, q, k, v, scale)
        return wire

    def _split(
        self, layout: _Layout, forward: Callable, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> torch.Tensor:
        from .minimax_h3_layout import scale_layout, to_wire

        plan = self.request.plan
        assert plan is not None
        rank = dist.get_rank(self.request.group)
        world, _, local, _, _ = layout
        if rank == plan.owner:
            whole = laser_attention(forward, q[:, :, :-1], k[:, :, :-1], v[:, :, :-1], scale)
            keep = [i for i in range(world) if i not in plan.helpers]
            part_q = torch.cat([q[:, i * local : (i + 1) * local, -1:] for i in keep], dim=1)
            part = laser_attention(forward, part_q, k[:, :, -1:], v[:, :, -1:], scale)
            pieces = [torch.zeros_like(part[:, :, :local])] * world
            for i, piece in zip(keep, part.split(local, dim=2), strict=True):
                pieces[i] = piece
            return to_wire(torch.cat((whole, torch.cat(pieces, dim=2)), dim=1), layout)
        wire = to_wire(laser_attention(forward, q, k, v, scale), layout)
        if rank in plan.helpers:
            kv = self.kv[:, : k.size(1)]
            part = laser_attention(forward, self.query, kv[:, :, :1], kv[:, :, 1:], scale)
            self.patch = self.column, scale_layout(part, local, to_bnsd=False)
        return wire

    def _restore(self, local: torch.Tensor) -> None:
        if self.patch is not None:
            column, value = self.patch
            local[:, :, column : column + 1].copy_(value)

    def finish(self, local: torch.Tensor) -> torch.Tensor:
        if not self.request.measuring:
            self._restore(local)
            self.request.applied += 1
        elif self.source is not None:
            from vllm_omni.diffusion.distributed.comm import exchange_packed_reverse

            mid = _mark(local.device)
            self._gather_head()
            wire = self._split(*self.replay)
            result = exchange_packed_reverse(wire, self.request.group, False)
            self._restore(result)
            end = _mark(local.device)
            exact = (
                result.stride() == local.stride()
                and torch.equal(result.view(torch.int16), local.view(torch.int16))
                and bool(torch.isfinite(result).all().item())
            )
            self.request.probes.append((self.start, mid, end, exact))
            if len(self.request.probes) == _PROBES:
                self.request.decide()
        return local
