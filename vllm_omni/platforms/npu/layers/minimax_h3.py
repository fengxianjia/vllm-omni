# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend fast paths for MiniMax-H3 DiT projections and dense attention."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from .minimax_h3_split import SplitCall

# Keep the normal Linear.forward, hooks, bias handling and quantized base projection.
_Kind = Literal["qkv", "wide"]
_projection: ContextVar[tuple[torch.nn.Module, _Kind, tuple[int, ...] | None] | None] = ContextVar(
    "minimax_h3_projection", default=None
)


def project(layer: torch.nn.Module, x: torch.Tensor, kind: _Kind, widths: tuple[int, ...] | None = None):
    """Limit the changed output contract to the calling H3 DiT projection."""
    if torch.compiler.is_compiling() or torch.is_grad_enabled():
        return layer(x)
    token = _projection.set((layer, kind, widths))
    try:
        return layer(x)
    finally:
        _projection.reset(token)


def lora_update(layer, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
    """None means no write took place and the caller should use its original implementation."""
    target = _projection.get()
    if target is None or target[0] is not layer:
        return None
    _, kind, expected = target
    count = 3 if kind == "qkv" else 2
    if (
        x.ndim != 2
        or not x.size(0)
        or base.ndim != 2
        or x.size(0) != base.size(0)
        or base.dtype != torch.bfloat16
        or x.dtype != base.dtype
        or base.device != x.device
        or getattr(layer, "tp_size", None) != 1
        or torch.is_grad_enabled()
        or getattr(layer, "_diffusion_lora_epilogue_scale", None) is not None
        or tuple(getattr(layer, "_diffusion_lora_active_slices", None) or ()) != (True,) * count
    ):
        return None
    a = getattr(layer, "lora_a_stacked", ())
    b = getattr(layer, "lora_b_stacked", ())
    if not a or not b or len(a) != count or len(b) != count or any(t.ndim != 4 for t in b):
        return None
    widths = tuple(getattr(layer, "output_slices", None) or (t.size(2) for t in b))
    if len(widths) != count or sum(widths) != base.size(1) or (expected is not None and tuple(expected) != widths):
        return None
    for left, right, width in zip(a, b, widths):
        if (
            left.ndim != 4
            or left.dtype != x.dtype
            or right.dtype != x.dtype
            or left.device != x.device
            or right.device != x.device
            or left.shape[0] < 1
            or right.shape[0] < 1
            or left.shape[1] != 1
            or right.shape[1] != 1
            or left.shape[3] != x.size(1)
            or not width
            or right.shape[2] != width
            or not left.shape[2]
            or left.shape[2] != right.shape[3]
        ):
            return None
    if kind == "wide":
        if widths[0] != widths[1] or a[0].shape != a[1].shape or not base.is_contiguous():
            return None
        # The layer clears this verdict on every allocation, reset and adapter binding.
        if layer._h3_shared_a is None:
            layer._h3_shared_a = torch.equal(a[0][0, 0].view(torch.int16), a[1][0, 0].view(torch.int16))
        if not layer._h3_shared_a:
            return None

    if kind == "qkv":
        return tuple(
            torch.addmm(y, x @ left[0, 0].t(), right[0, 0].t())
            for y, left, right in zip(base.split(widths, dim=-1), a, b)
        )
    shrink = x @ a[0][0, 0].t()
    weight = torch.cat([right[0, 0] for right in b], dim=0)
    return torch.addmm(base, shrink, weight.t(), out=base)


def wire_layout(group: dist.ProcessGroup, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[int, ...] | None:
    """Only strict Ulysses calls this after the forward exchanges, with its own group."""
    if (
        group is None
        or not dist.is_initialized()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or q.ndim != 4
        or q.device.type != "npu"
        or q.dtype != torch.bfloat16
        or k.shape != q.shape
        or v.shape != q.shape
        or k.dtype != q.dtype
        or k.device != q.device
        or v.dtype != q.dtype
        or v.device != q.device
    ):
        return None
    batch, length, heads, dim = q.shape
    world = dist.get_world_size(group)
    if batch != 1 or world <= 1 or not length or not heads or length % world or dim != 128:
        return None
    return (world, heads, length // world, batch, dim)


def try_wire(
    layout: tuple[int, ...],
    forward: Callable[..., torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: int,
    scale: float,
    split: "SplitCall | None" = None,
) -> torch.Tensor | None:
    """Pack the attention output for the reverse exchange without a second layout copy."""
    from vllm.triton_utils import HAS_TRITON

    world, heads, local, batch, dim = layout
    if (
        not HAS_TRITON
        or q.shape != (batch, local * world, heads, dim)
        or not 0 < valid <= q.size(1)
        or k.shape != (batch, valid, heads, dim)
        or v.shape != k.shape
    ):
        return None
    from .minimax_h3_layout import to_wire

    if split is not None:
        return split.compute(layout, forward, q, k, v, scale)
    return to_wire(laser_attention(forward, q, k, v, scale), layout)


def laser_attention(
    forward: Callable[..., torch.Tensor], q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    from .minimax_h3_layout import scale_layout

    # Q keeps the padded length. K and V have already been sliced to the valid prefix.
    qs = scale_layout(q, q.shape[1], to_bnsd=True)
    ks = scale_layout(k, k.shape[1], to_bnsd=True)
    vs = scale_layout(v, v.shape[1], to_bnsd=True)
    return forward(
        qs,
        ks,
        vs,
        attn_mask=None,
        opt_mode="manual",
        op_type="fused_attn_score",
        layout="BNSD",
        head_first=True,
        scale=scale * 256.0**2,
    )
