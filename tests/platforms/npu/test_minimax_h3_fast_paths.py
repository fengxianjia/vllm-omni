# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU checks for MiniMax-H3 projection ownership and Ulysses packing."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from vllm import triton_utils

from vllm_omni.diffusion.attention.parallel import ulysses
from vllm_omni.lora.layers.base_linear import OmniBaseLinearLayerWithLoRA
from vllm_omni.platforms.npu.layers import minimax_h3 as h3

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Projection(OmniBaseLinearLayerWithLoRA):
    """Exercise the NPU helper with CPU tensors and the original LoRA reference."""

    def __init__(self, widths):
        torch.nn.Module.__init__(self)
        self.tp_size = 1
        self.output_slices = widths
        self._diffusion_lora_active_slices = (True,) * len(widths)
        a = torch.arange(6, dtype=torch.bfloat16).reshape(1, 1, 2, 3)
        self.lora_a_stacked = tuple(a.clone() for _ in widths)
        self.lora_b_stacked = tuple(torch.full((1, 1, w, 2), i + 1, dtype=a.dtype) for i, w in enumerate(widths))
        self.base = torch.ones((5, sum(widths)), dtype=a.dtype)

    def forward(self, x):
        return h3.lora_update(self, x, self.base)


@torch.inference_mode()
def test_qkv_direct_matches_sliced_reference_only_in_projection():
    layer = _Projection((4, 2, 2))
    x = torch.arange(15, dtype=torch.bfloat16).reshape(5, 3)
    layer.lora_a_stacked[1].neg_()
    expected = layer._add_lora_delta(x, layer.base.clone())
    result = h3.project(layer, x, "qkv", layer.output_slices)
    assert isinstance(result, tuple) and len(result) == 3
    assert torch.equal(torch.cat(result, dim=-1).view(torch.int16), expected.view(torch.int16))
    assert layer(x) is None
    assert h3.project(layer, x, "qkv", (2, 4, 2)) is None
    layer.suspend_lora()
    assert h3.project(layer, x, "qkv", layer.output_slices) is None
    layer.resume_lora()
    layer._diffusion_lora_active_slices = (True, False, True)
    assert h3.project(layer, x, "qkv", layer.output_slices) is None
    assert torch.equal(layer.base, torch.ones_like(layer.base))


@torch.inference_mode()
def test_gate_up_rechecks_weights_when_buffers_change():
    layer = _Projection((4, 4))
    x = torch.arange(15, dtype=torch.bfloat16).reshape(5, 3)
    expected = layer._add_lora_delta(x, layer.base.clone())
    assert h3.project(layer, x, "wide") is layer.base
    assert torch.equal(layer.base.view(torch.int16), expected.view(torch.int16))
    layer._move_lora_buffers(torch.device("cpu"))
    layer.lora_a_stacked[1].neg_()
    assert h3.project(layer, x, "wide") is None
    assert torch.equal(layer.base.view(torch.int16), expected.view(torch.int16))


def test_no_triton_leaves_attention_to_the_backend(monkeypatch):
    monkeypatch.setattr(triton_utils, "HAS_TRITON", False)
    q = torch.ones(1, 18, 2, 128, dtype=torch.bfloat16)
    k = q[:, :15]
    assert h3.try_wire((2, 2, 9, 1, 128), pytest.fail, q, k, k, 15, 0.125) is None


@pytest.mark.parametrize("world,heads", [(2, 5), (3, 4), (4, 14), (8, 7)])
@torch.inference_mode()
def test_packed_reverse_matches_standard_exchange(monkeypatch, world, heads):
    group = object()
    sp = SimpleNamespace(ulysses_group=group, ulysses_world_size=world, ring_world_size=1)
    strategy = ulysses.UlyssesParallelAttention(sp, 2, 1, False)
    calls = []

    def exchange(dst, src, group):
        calls.append(group)
        dst.copy_(src.flip(0))

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda g: world if g is group else 1)
    monkeypatch.setattr(dist, "all_to_all_single", exchange)
    shape = (1, 33 * world, heads, 128)
    q = SimpleNamespace(device=SimpleNamespace(type="npu"), shape=shape, dtype=torch.bfloat16, ndim=4)
    layout = h3.wire_layout(group, q, q, q)
    assert layout == (world, heads, 33, 1, 128)
    assert h3.wire_layout(object(), q, q, q) is None
    ctx = ulysses._UlyssesCtx(
        name="ulysses", ulysses_pg=group, scatter_idx=2, gather_idx=1, use_sync=False, h3_wire_layout=layout
    )
    standard = torch.randn(shape, dtype=torch.bfloat16)
    packed = standard.reshape(1, world, 33, heads, 128).permute(1, 3, 2, 0, 4).contiguous()
    expected = strategy.post_attention(standard, ctx)
    actual = strategy.post_attention(packed, ctx)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    with pytest.raises(ValueError, match="Invalid H3 packed result"):
        strategy.post_attention(packed[:-1], ctx)
    assert calls == [group, group]
