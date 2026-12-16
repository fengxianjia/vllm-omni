# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU contracts for optional H3 head redistribution, with no accelerator imports."""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from vllm import triton_utils

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.parallel import ulysses
from vllm_omni.diffusion.distributed import comm
from vllm_omni.platforms.npu.layers import minimax_h3 as h3
from vllm_omni.platforms.npu.layers import minimax_h3_split as split

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@torch.inference_mode()
def test_disabled_dense_attention_keeps_original_exchanges_and_output(monkeypatch):
    group = object()
    sp = SimpleNamespace(ulysses_group=group, ulysses_world_size=2, ring_world_size=1)
    strategy = ulysses.UlyssesParallelAttention(sp, 2, 1, False)
    layout = (2, 2, 3, 1, 128)
    calls = []

    def exchange(dst, src, group):
        calls.append(group)
        dst.copy_(src)

    def pack(x, spec):
        assert spec == layout
        return (x * 256).reshape(1, 2, 2, 3, 128).permute(2, 1, 3, 0, 4).contiguous()

    def attention(q, k, v, **kwargs):
        assert k.shape == v.shape == (1, 2, 5, 128)
        assert kwargs["scale"] == 0.125 * 256**2
        return q

    # Run the real strict Ulysses exchange and BF16 wire path with CPU layout kernels.
    ops = SimpleNamespace(to_wire=pack, scale_layout=lambda x, n, to_bnsd: x.transpose(1, 2) / 256)
    monkeypatch.setitem(sys.modules, split.__package__ + ".minimax_h3_layout", ops)
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(attention_forward=attention))
    monkeypatch.setattr(ulysses, "get_ulysses_mode", lambda default: "strict")
    monkeypatch.setattr(dist, "get_world_size", lambda pg: 2)
    monkeypatch.setattr(dist, "all_to_all_single", exchange)
    monkeypatch.setattr(dist, "all_gather_into_tensor", pytest.fail)
    monkeypatch.setattr(split, "_mark", pytest.fail)
    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    monkeypatch.setattr(h3, "wire_layout", lambda *args: layout)
    x = torch.arange(3 * 4 * 128, dtype=torch.bfloat16).view(1, 3, 4, 128)
    cu = torch.tensor([0, 5, 6], dtype=torch.int32)
    meta = AttentionMetadata(
        extra={
            "_h3_dense": True,
            "valid_kv_length": 5,
            "laser_input_scale": 256,
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": 5,
            "max_seqlen_k": 5,
        }
    )
    q, k, v, meta, ctx = strategy.pre_attention(x, x, x, meta)
    assert ctx.h3_split is None and "_h3_split_call" not in meta.extra
    backend = FlashAttentionImpl(num_heads=2, head_size=128, softmax_scale=0.125, causal=False)
    wire = backend._forward_prefix_kv_slice_npu(q, k, v, meta.extra)
    assert wire is not None and wire.shape == layout
    out = strategy.post_attention(wire, ctx)
    assert calls == [group] * 4  # Q, K, V and the original reverse exchange.
    assert torch.equal(x.view(torch.int16), out.view(torch.int16))


def test_only_consistent_imbalance_with_helper_capacity_qualifies():
    assert split.choose_plan([[210, 208], [201, 198], [232, 227], [215, 211]], 14) == split.Plan(2, (0, 1))
    assert split.choose_plan([[202, 212], [212, 202]], 8) is None
    assert split.choose_plan([[200, 200], [201, 201]], 8) is None
    assert split.choose_plan([[200, 200]], 8) is None
    assert split.choose_plan([[200, 200], [300, 300]], 1) is None


@torch.inference_mode()
def test_single_rank_and_unsupported_inputs_do_not_probe(monkeypatch):
    group = object()
    x = torch.zeros(1, 4, 4, 128, dtype=torch.bfloat16)
    extra = {"valid_kv_length": 4, "laser_input_scale": 256}
    monkeypatch.setattr(dist, "get_world_size", lambda pg: 1)
    monkeypatch.setattr(dist, "all_gather_into_tensor", pytest.fail)
    monkeypatch.setattr(split, "_mark", pytest.fail)
    with split.HeadSplit().request():
        assert split.begin_call(group, x, x, x, extra) is None

    # All ranks must still participate in the initial eligibility exchange.
    monkeypatch.setattr(dist, "get_world_size", lambda pg: 2)
    monkeypatch.setattr(dist, "get_rank", lambda pg: 0)
    monkeypatch.setattr(split, "_gather", lambda pg, dev, row: [row, row])
    with split.HeadSplit().request():
        for _ in range(10):
            assert split.begin_call(group, x, x, x, extra) is None
        assert not split._current.get().calibrating


def test_plan_never_leaks_across_group_geometry_or_cancelled_request(monkeypatch):
    group = object()
    shape = (4, 8, 14, 128, 31)
    device = torch.device("cpu")
    policy = split.HeadSplit()
    policy.group, policy.shape, policy.remaining = group, shape, 3
    policy.plan = split.Plan(1, (0, 2))
    monkeypatch.setattr(split, "_gather", lambda pg, dev, row: [row] * 4)
    for pg, geometry in [(object(), shape), (group, (*shape[:-1], 30))]:
        run = split._Request(policy)
        run.start(pg, geometry, device, True)
        assert run.calibrating and run.plan is None
    with pytest.raises(RuntimeError, match="cancel"):
        with policy.request():
            run = split._current.get()
            run.start(group, shape, device, True)
            assert run.plan == policy.plan
            raise RuntimeError("cancel")
    assert policy.remaining == 3
    assert split._current.get() is None
    monkeypatch.setattr(split, "_gather", lambda pg, dev, row: [row, [0, *row[1:]], row, row])
    run = split._Request(policy)
    run.start(group, shape, device, True)
    assert run.plan is None and not run.calibrating and policy.remaining == 0


@pytest.mark.parametrize(
    ("match", "probe_us", "reason"),
    [
        (1, (80, 80, 80), "verified"),
        (0, (80, 80, 80), "mismatch"),
        (1, (80, 80, 0), "no_gain"),
        (1, (80, 80, 150), "no_gain"),  # Positive median, negative mean.
        (1, (80, 101, 101), "no_gain"),  # Positive mean, negative median.
    ],
)
def test_probes_require_all_ranks_and_net_gain(monkeypatch, match, probe_us, reason):
    policy = split.HeadSplit()
    plan = split.Plan(0, (1,))
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    peer = [match, *(t for duration in probe_us for t in (100, duration))]
    monkeypatch.setattr(split, "_gather", lambda pg, dev, row: [row, peer])
    with policy.request():
        run = split._current.get()
        run.group, run.device, run.calibrating, run.plan = object(), torch.device("cpu"), True, plan
        start = SimpleNamespace(elapsed_time=lambda end: 0.1)
        mid = SimpleNamespace(elapsed_time=lambda end: 0.08)
        run.probes = [(start, mid, SimpleNamespace(synchronize=lambda: None), True)] * 4
        run.decide()
        assert run.reason == reason
        assert policy.plan is None
    assert policy.plan == (plan if reason == "verified" else None)


@pytest.mark.parametrize("mismatch", [False, True])
@torch.inference_mode()
def test_fourth_probe_switches_only_the_following_call_and_expires(monkeypatch, mismatch):
    policy = split.HeadSplit()
    group = object()
    device = SimpleNamespace(type="npu")
    shard = SimpleNamespace(shape=(1, 4, 4, 128), device=device, dtype=torch.bfloat16)
    extra = {"valid_kv_length": 7, "laser_input_scale": 256}
    local = torch.ones(1, 4, 4, 128, dtype=torch.bfloat16)
    durations = iter([0.1] * 24 + [0.1, 0.08] * 3)

    def gather(pg, dev, row):
        if len(row) == 2:  # Two equal-work sampling windows.
            assert row == [100, 100]
            return [row, [150, 150]]
        return [row, row]

    def mark(device):
        return SimpleNamespace(synchronize=lambda: None, elapsed_time=lambda end: next(durations))

    def begin():
        return split.begin_call(group, shard, shard, shard, extra)

    def candidate(call, *args):
        result = local.clone()
        if mismatch and call.request.calls == 36:
            result.view(torch.int16).view(-1)[0] += 1
        return result

    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    monkeypatch.setattr(dist, "get_world_size", lambda pg: 2)
    monkeypatch.setattr(dist, "get_rank", lambda pg: 0)
    monkeypatch.setattr(split, "_gather", gather)
    monkeypatch.setattr(split, "_mark", mark)
    monkeypatch.setattr(split, "laser_attention", lambda *args: local)
    monkeypatch.setattr(split.SplitCall, "_gather_head", lambda self: None)
    monkeypatch.setattr(split.SplitCall, "_split", candidate)
    monkeypatch.setattr(comm, "exchange_packed_reverse", lambda x, group, sync: x)
    ops = SimpleNamespace(to_wire=lambda x, spec: x)
    monkeypatch.setitem(sys.modules, split.__package__ + ".minimax_h3_layout", ops)

    with policy.request():
        run = split._current.get()
        for index in range(1, 401):
            call = begin()
            if index <= 8 or (mismatch and index > 36):
                assert call is None
                continue
            result = call.compute((2, 2, 4, 1, 128), pytest.fail, local, local, local, 1.0)
            output = call.finish(result)
            assert (output is local) == (index <= 36)
            assert run.applied == (0 if mismatch else max(0, index - 36))
        assert len(run.probes) == 4
        assert run.reason == ("mismatch" if mismatch else "verified")
        assert policy.plan is None
    assert policy.plan == (None if mismatch else split.Plan(1, (0,)))

    for _ in range(15):
        with policy.request():
            assert (begin() is None) == mismatch
            assert split._current.get().reason == "cached"
    with policy.request():
        assert begin() is None
        assert split._current.get().calibrating


@pytest.mark.parametrize(("world", "owner"), [(2, 0), (4, 2), (8, 5)])
@torch.inference_mode()
def test_split_reassembles_every_query_with_complete_unpadded_kv(monkeypatch, world, owner):
    local, heads, dim = 5, 3, 4
    full = local * world
    valid = full - 2
    group = object()
    helpers = tuple(i for i in range(world) if i != owner)[: world // 2]
    column = (owner + 1) * heads - 1
    generator = torch.Generator().manual_seed(5)
    q, k, v = torch.randint(-3, 4, (3, 1, full, world * heads, dim), generator=generator).bfloat16()
    v[:, valid:] = 999
    layout = (world, heads, local, 1, dim)
    rank: int

    def pack(x, spec):
        return x.view(1, heads, world, local, dim).permute(2, 1, 3, 0, 4).contiguous()

    def attend(fn, x, keys, values, scale):
        # The result depends on every key/value row and the individual query.
        assert keys.size(1) == values.size(1) == valid
        return (x.float() + (keys.float() * values.float()).sum(1, keepdim=True)).bfloat16().transpose(1, 2)

    def gather(dst, packet, group):
        expected = torch.stack((k[0, :, column], v[0, :, column]), 1)
        assert torch.equal(packet, expected[rank * local : (rank + 1) * local])
        dst.copy_(expected)

    ops = SimpleNamespace(to_wire=pack, scale_layout=lambda x, n, to_bnsd: x.transpose(1, 2).contiguous())
    monkeypatch.setitem(sys.modules, split.__package__ + ".minimax_h3_layout", ops)
    monkeypatch.setattr(split, "laser_attention", attend)
    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(dist, "get_rank", lambda pg: rank)
    calls, wires = [], []
    for rank in range(world):
        run = split._Request(split.HeadSplit())
        run.group, run.shape, run.plan = group, (world, local, heads, dim, valid), split.Plan(owner, helpers)
        source = tuple(x[:, rank * local : (rank + 1) * local] for x in (q, k, v))
        call = split.SplitCall(run, source)
        columns = slice(rank * heads, (rank + 1) * heads)
        wires.append(
            call.compute(layout, pytest.fail, q[:, :, columns], k[:, :valid, columns], v[:, :valid, columns], 1)
        )
        calls.append(call)
    outputs = []
    for rank, call in enumerate(calls):
        received = torch.cat([wire[rank] for wire in wires]).transpose(0, 2).contiguous()
        outputs.append(call.finish(received))
    expected = attend(None, q, k[:, :valid], v[:, :valid], 1).transpose(1, 2)
    assert torch.equal(torch.cat(outputs, dim=1).view(torch.int16), expected.view(torch.int16))
