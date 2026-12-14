# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniMax-H3 BF16 scaling, layout conversion and packing for Ulysses."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _bf16_as_fp32(x):
    return (x.to(tl.uint16, bitcast=True).to(tl.uint32) << 16).to(tl.float32, bitcast=True)


@triton.jit
def _bf16_rne(x):
    bits = x.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    high = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded)
    return high.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _h3_scale_layout_kernel(
    x,
    y,
    length: tl.constexpr,
    heads: tl.constexpr,
    d: tl.constexpr,
    src_s: tl.constexpr,
    src_h: tl.constexpr,
    src_d: tl.constexpr,
    dst_s: tl.constexpr,
    dst_h: tl.constexpr,
    factor: tl.constexpr,
    rows: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tile % heads
    token = (tile // heads) * rows + tl.arange(0, rows)
    dim = tl.arange(0, d)
    src = token[:, None] * src_s + head * src_h + dim[None, :] * src_d
    dst = token[:, None] * dst_s + head * dst_h + dim[None, :]
    val = _bf16_as_fp32(tl.load(x + src, mask=token[:, None] < length, other=0))
    tl.store(y + dst, _bf16_rne(val * factor), mask=token[:, None] < length)


def scale_layout(x: torch.Tensor, valid: int, *, to_bnsd: bool) -> torch.Tensor:
    # B=1. Torch passes the view's first element to Triton, including its
    # storage offset. The K/V prefix length and the real input strides are independent.
    s_axis, h_axis = (1, 2) if to_bnsd else (2, 1)
    heads, dim = x.shape[h_axis], x.shape[3]
    if x.shape[0] != 1 or dim != 128 or not 0 < valid <= x.shape[s_axis] or x.dtype != torch.bfloat16:
        raise ValueError("H3 layout expects a nonempty BF16 prefix, B=1, D=128")
    shape = (1, heads, valid, dim) if to_bnsd else (1, valid, heads, dim)
    out = torch.empty(shape, dtype=x.dtype, device=x.device)
    rows = 32
    _h3_scale_layout_kernel[(triton.cdiv(valid, rows) * heads,)](
        x,
        out,
        valid,
        heads,
        dim,
        x.stride(s_axis),
        x.stride(h_axis),
        x.stride(3),
        out.stride(h_axis),
        out.stride(s_axis),
        1 / 256.0 if to_bnsd else 256.0,
        rows,
    )
    return out


@triton.jit
def _scale_to_wire(
    x,
    y,
    shard: tl.constexpr,
    h: tl.constexpr,
    d: tl.constexpr,
    tiles: tl.constexpr,
    src_h: tl.constexpr,
    src_s: tl.constexpr,
    src_d: tl.constexpr,
    rows: tl.constexpr,
):
    tile = tl.program_id(0)
    block = tile // tiles
    peer = block // h
    head = block % h
    row = (tile % tiles) * rows + tl.arange(0, rows)
    col = tl.arange(0, d)
    src = head * src_h + (peer * shard + row[:, None]) * src_s + col[None, :] * src_d
    dst = (block * shard + row[:, None]) * d + col[None, :]
    value = _bf16_as_fp32(tl.load(x + src, mask=row[:, None] < shard, other=0))
    tl.store(y + dst, _bf16_rne(value * 256.0), mask=row[:, None] < shard)


def to_wire(x: torch.Tensor, layout: tuple[int, ...]) -> torch.Tensor:
    world, heads, local, batch, dim = layout
    if x.shape != (batch, heads, world * local, dim) or x.dtype != torch.bfloat16:
        raise ValueError("Unexpected H3 attention output before reverse communication")
    wire = torch.empty(layout, device=x.device, dtype=x.dtype)
    rows = 32
    tiles = triton.cdiv(local, rows)
    _scale_to_wire[(world * heads * tiles,)](
        x, wire, local, heads, dim, tiles, x.stride(1), x.stride(2), x.stride(3), rows
    )
    return wire
