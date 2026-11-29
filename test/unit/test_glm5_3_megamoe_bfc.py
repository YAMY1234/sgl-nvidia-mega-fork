# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MEGA_MOE_BFC on CPU: the switch, and the index arithmetic of megamoe_bfc/kernel.py against the
stock router's pool layout (Python models of both; the kernel itself needs the GPU)."""

import random
import sys

import pytest

from sgl_nvidia_mega.glm5_3.megamoe_bfc import plugin_hook

PADDING = 128


def _padded(n):
    return (n + PADDING - 1) // PADDING * PADDING


def _stock_pool(counts, dest, experts):
    """Stock router: pool index -> (src, within-expert index) on rank ``dest``
    (helper prefix over padded totals, ring offset from the count matrix)."""
    world = len(counts)
    pool = {}
    base = 0
    for e in range(dest * experts, (dest + 1) * experts):
        for src in range(world):
            ring_position = (src - dest + world) % world
            ring_offset = sum(counts[(dest + k) % world][e] for k in range(ring_position))
            for j in range(counts[src][e]):
                pool[base + ring_offset + j] = (src, j)
        base += _padded(sum(counts[s][e] for s in range(world)))
    return pool


def _bfc_full_pool(counts, dest, experts):
    """kernel._token_in, full mode: owned sizes, padded pool begin per expert, ring scan per row."""
    world = len(counts)
    pool = {}
    ring = [[counts[(dest + k) % world][dest * experts + e] for k in range(world)] for e in range(experts)]
    pool_begin = 0
    for e in range(experts):
        total = sum(ring[e])
        for t in range(total):
            begin, position, slot = 0, 0, 0
            for k in range(world):
                if begin <= t < begin + ring[e][k]:
                    position, slot = k, t - begin
                begin += ring[e][k]
            pool[pool_begin + t] = ((dest + position) % world, slot)
        pool_begin += _padded(total)
    return pool


def _bfc_counts_push(counts, src, global_expert, experts):
    """kernel._push_placed_routes: the destination begin of ``src``'s routes to ``global_expert``."""
    world = len(counts)
    dest = global_expert // experts
    first = dest * experts
    pool_base = sum(_padded(sum(counts[s][e] for s in range(world))) for e in range(first, global_expert))
    local_ring = (src - dest + world) % world
    ring_offset = sum(counts[lane][global_expert] for lane in range(world) if (lane - dest + world) % world < local_ring)
    return pool_base + ring_offset


def _counts(world, experts, seed):
    rng = random.Random(seed)
    hot = rng.randrange(world * experts)
    return [
        [rng.choice((0, 0, 1, 3, 7, 40)) + (90 if e == hot else 0) for e in range(world * experts)]
        for _ in range(world)
    ]


@pytest.mark.parametrize("world,experts", [(16, 16), (4, 64), (8, 32)])
@pytest.mark.parametrize("seed", range(4))
def test_full_mode_pool_matches_stock(world, experts, seed):
    counts = _counts(world, experts, seed)
    for dest in range(world):
        assert _bfc_full_pool(counts, dest, experts) == _stock_pool(counts, dest, experts)


@pytest.mark.parametrize("world,experts", [(16, 16), (4, 64)])
@pytest.mark.parametrize("seed", range(4))
def test_counts_mode_placement_matches_stock(world, experts, seed):
    counts = _counts(world, experts, seed)
    for g in range(world * experts):
        dest = g // experts
        stock = _stock_pool(counts, dest, experts)
        for src in range(world):
            begin = _bfc_counts_push(counts, src, g, experts)
            for j in range(counts[src][g]):
                assert stock[begin + j] == (src, j)


def test_word_encodings_round_trip():
    tag = 0xFFFFFFFF
    count_lo, count_hi = 65535, 7
    word = (tag << 32) | ((count_lo | (count_hi << 16)) & 0xFFFFFFFF)
    assert word >> 32 == tag and word & 0xFFFF == count_lo and (word >> 16) & 0xFFFF == count_hi
    token, topk, rank = 65535, 255, 31
    low = token | (topk << 16) | (rank << 24)
    word = (tag << 32) | low
    assert (word & 0xFFFF, (word >> 16) & 0xFF, (word >> 24) & 0xFF) == (token, topk, rank)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("MEGA_MOE_BFC", raising=False)
    assert plugin_hook.settings() is None
    assert plugin_hook.register() is False
    monkeypatch.setenv("MEGA_MOE_BFC", "0")
    assert plugin_hook.register() is False
    assert "sgl_nvidia_mega.glm5_3.megamoe_bfc.kernel" not in sys.modules


def test_settings(monkeypatch):
    monkeypatch.setenv("MEGA_MOE_BFC", "counts")
    monkeypatch.setenv("MEGA_MOE_BFC_POLL_NS", "256")
    assert plugin_hook.settings() == ("counts", 256, False, True)
    monkeypatch.setenv("MEGA_MOE_BFC", "yes")
    with pytest.raises(ValueError):
        plugin_hook.settings()
