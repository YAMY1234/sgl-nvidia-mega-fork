# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Barrier-free count exchange for FlashInfer 0.7.3's inference MegaMoE kernel on the target GPU.

The stock router sends each rank's expert counts to every peer, and every push waits for all
of them before it can place its routes in the destination pool. Here no router CTA waits for
a peer:

- Counts: one 64-bit word per pair of experts, ``tag << 32 | count_hi << 16 | count_lo``,
  stored with a relaxed system-scope store right after the histogram. Every word is written
  on every launch.
- Rows (mode ``full``): each route goes from the histogram registers to a fixed slot
  ``rows[src][expert][within-expert index]`` of its destination as one tagged word. The
  destination rebuilds the stock pool layout (expert-major, sources in ring order from
  itself, within-expert order) from the counts and polls each row's word before it pulls.
- Rows (mode ``counts``): the stock sort and the per-warp pool placement of the tagged
  dispatch option, but the placement reads the count words instead of the bulk size rows.

The tag is a per-rank launch epoch plus one: every rank advances its epoch once per launch,
after the kernel tail's NVLink barrier, so a word from an earlier launch never matches. Pool
contents, arithmetic and outputs are those of the stock kernel. Every EP rank must make the
same choice.
"""

import hashlib
import importlib
import logging

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64, T, dsl_user_op
from flashinfer.moe_ep.kernel_src.sm107.next_cutedsl_megamoe import bootstrap_paths

# Puts FlashInfer's vendored kernel tree (package ``sources``) on sys.path.
bootstrap_paths()

from sources.communication.nvlink_domain.token_comm import (  # noqa: E402
    TokenCommNonDeterministic,
    _copy_atom,
    _MetadataPushRouter,
)
from sources.communication.token_protocol import TokenSrcMetadata  # noqa: E402
from sources.helpers.dsl_helpers import smem_exclusive_prefix  # noqa: E402
from sources.helpers.flag_batch import make_flag_batch_tracker  # noqa: E402
from sources.helpers.iket_compat import iket  # noqa: E402
from sources.helpers.ptx_helpers import (  # noqa: E402
    cp_async_bulk_s2g,
    nanosleep,
    red_add_release_gpu_s32,
    stg_b64,
    tma_load_1d,
)
from sources.helpers.utils import ceil_div  # noqa: E402

logger = logging.getLogger(__name__)

# The FlashInfer 0.7.3 files this module replaces methods of, or relies on the call sites of.
PINNED_SHA256 = {
    "sources.communication.nvlink_domain.token_comm": "4731d31ad1871b24e6a22c1d6fad3bee33794a54ae0ec192632dc13d6f8d4134",
    "sources.kernel_src.rubin.inference.mega.block_scaled_swap_ab_mega_moe_kernel": (
        "a578368593bed9cf91b8dacf16fa65f8ab822a3001bb457e053f2b4b179013a0"
    ),
}

_EPOCH = "bfc.epoch"  # local Int32: tag = epoch + 1
_COUNTS = "bfc.counts"  # shared: [src][count word]
_ROWS = "bfc.rows"  # shared, full mode: [src][local expert][slot] tagged metadata
_ROW_SCORES = "bfc.row_scores"  # shared, full mode: tagged score bits, same index
_POOL_ROWS = "bfc.pool_rows"  # shared, counts mode: tagged metadata per pool row
_POOL_SCORES = "bfc.pool_scores"  # shared, counts mode: tagged score bits per pool row
_SCHED_SIZES = "bfc.sched_sizes"  # local: [CTA][local expert] for the scheduler warp
_PUSHES_DONE = "bfc.pushes_done"  # local, tail-reset, counts mode: push CTAs done
_RING_SMEM = "bfc.smem.ring_counts"  # [local expert][ring position]

_TOKEN_LIMIT = 1 << 16
_FIELD8_LIMIT = 1 << 8
_DEBUG_SPIN_LIMIT = 1 << 28

_mode = None  # "full" or "counts"
_poll_ns = 32
_debug = False
_proxy_fence = True
_inner_reset_tail = None
_logged = set()


@dsl_user_op
def _st_relaxed_sys_b64(address: Int64, value: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [address.ir_value(), value.ir_value()],
        "st.relaxed.sys.global.b64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_sys_b64(address: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [address.ir_value()],
            "ld.acquire.sys.global.b64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_relaxed_sys_b64(address: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [address.ir_value()],
            "ld.relaxed.sys.global.b64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "fence.proxy.async.global;", "", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


@dsl_user_op
def _trap(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "trap;", "", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _log_once(key, message: str) -> None:
    # Runs while CuTe DSL traces a kernel, once per compiled variant.
    if key not in _logged:
        _logged.add(key)
        logger.info(message)


def _count_row_words(component) -> int:
    # full: a source sends each destination the counts of that destination's experts;
    # counts: every rank receives every source's whole row (the pushes place routes from it).
    if _mode == "full":
        return component.experts_per_rank // 2
    return component.expert_count // 2


def _check(component) -> None:
    if component.router_data_cta_count != 1:
        raise ValueError(
            "MEGA_MOE_BFC needs a router with one data CTA (at most 16384 routes per rank), "
            f"got {component.router_data_cta_count}."
        )
    if (
        component.world_size > 32
        or component.experts_per_rank % (component.router_warps_per_cta if _mode == "full" else 2) != 0
        or component.max_tokens_per_rank >= _TOKEN_LIMIT
        or component.topk >= _FIELD8_LIMIT
    ):
        raise ValueError(
            "MEGA_MOE_BFC needs at most 32 ranks, an expert count per rank that is even (counts mode) or a multiple "
            "of the router's 16 experts per CTA (full mode), fewer than "
            f"{_TOKEN_LIMIT} tokens per rank and fewer than {_FIELD8_LIMIT} top-k slots, got "
            f"{component.world_size}, {component.experts_per_rank}, "
            f"{component.max_tokens_per_rank} and {component.topk}."
        )


def _check_main(token_comm) -> None:
    _check(token_comm)
    if token_comm.token_back_enabled:
        raise ValueError(
            "MEGA_MOE_BFC needs the BF16 combine with token_back_mode='epi_warps', got "
            f"{token_comm.token_back_mode!r} with {token_comm.combine_format}."
        )


# ----- Tagged words -----


@cute.jit
def _tag(device_workspace) -> Int32:
    # The epoch is in [0, 2**32 - 2], so the tag is never zero.
    return cute.arch.load(device_workspace.ptr(_EPOCH), Int32, sem="relaxed", scope="gpu") + Int32(1)


@cute.jit
def _tagged_word(tag: Int32, low: Int32) -> Int64:
    return (Int64(tag) << Int64(32)) | (Int64(low) & Int64(0xFFFFFFFF))


@cute.jit
def _poll(address: Int64, tag: Int32) -> Int64:
    word = _ld_acquire_sys_b64(address)
    if cutlass.const_expr(_debug):
        spins = Int32(0)
        while Int32(word >> Int64(32)) != tag:
            nanosleep(_poll_ns)
            word = _ld_acquire_sys_b64(address)
            spins = spins + Int32(1)
            if spins == Int32(_DEBUG_SPIN_LIMIT):
                cute.printf("MEGA_MOE_BFC poll timeout: address {} tag {} word {}", address, tag, word)
                _trap()
    else:
        while Int32(word >> Int64(32)) != tag:
            nanosleep(_poll_ns)
            word = _ld_acquire_sys_b64(address)
    return word


@cute.jit
def _metadata_low(token: Int32, topk: Int32, rank: Int32) -> Int32:
    return token | (topk << Int32(16)) | (rank << Int32(24))


@cute.jit
def _decode_metadata(word: Int64) -> TokenSrcMetadata:
    return TokenSrcMetadata(
        src_rank=Int32((word >> Int64(24)) & Int64(0xFF)),
        src_token=Int32(word & Int64(0xFFFF)),
        src_topk=Int32((word >> Int64(16)) & Int64(0xFF)),
    )


@cute.jit
def _float_bits(value) -> Int32:
    scratch = cute.make_rmem_tensor((1,), cutlass.Float32)
    scratch[0] = value
    return cute.recast_tensor(scratch, cutlass.Int32)[0]


@cute.jit
def _wait_words(words: cute.Tensor, address: Int64, tag: Int32, count: int) -> None:
    """Fills ``words`` with ``count`` consecutive tagged words: relaxed loads all in flight, re-read until
    every tag matches, then one system fence (an acquire pattern for every word this thread read)."""
    for k in cutlass.range_constexpr(count):
        words[k] = _ld_relaxed_sys_b64(address + Int64(8 * k))
    ready = Int32(0)
    spins = Int32(0)
    while ready == Int32(0):
        ready = Int32(1)
        for k in cutlass.range_constexpr(count):
            if Int32(words[k] >> Int64(32)) != tag:
                ready = Int32(0)
        if ready == Int32(0):
            nanosleep(_poll_ns)
            for k in cutlass.range_constexpr(count):
                if Int32(words[k] >> Int64(32)) != tag:
                    words[k] = _ld_relaxed_sys_b64(address + Int64(8 * k))
            if cutlass.const_expr(_debug):
                spins = spins + Int32(1)
                if spins == Int32(_DEBUG_SPIN_LIMIT):
                    cute.printf("MEGA_MOE_BFC count timeout: address {} tag {}", address, tag)
                    _trap()
    cute.arch.fence_acq_rel_sys()


@cute.jit
def _gather_counts(component, device_workspace, tag: Int32, local_rank: Int32, sums: cute.Tensor, ring, lane: Int32):
    """One warp waits for every source's counts of this rank's experts; lane 0 writes the sums.

    ``ring`` (full mode) gets ``[local expert][ring position]`` counts, ring position 0 = this rank.
    """
    world = component.world_size
    row_words = _count_row_words(component)
    first_word = Int32(0)
    if cutlass.const_expr(_mode == "counts"):
        first_word = local_rank * Int32(component.experts_per_rank // 2)
    counts_address = device_workspace.ptr(_COUNTS).toint()
    words = cute.make_rmem_tensor((component.experts_per_rank // 2,), cutlass.Int64)
    for k in cutlass.range_constexpr(component.experts_per_rank // 2):
        words[k] = Int64(0)
    if lane < Int32(world):
        _wait_words(
            words,
            counts_address + (Int64(lane) * Int64(row_words) + Int64(first_word)) * Int64(8),
            tag,
            component.experts_per_rank // 2,
        )
    for k in cutlass.range_constexpr(component.experts_per_rank // 2):
        count_lo = Int32(0)
        count_hi = Int32(0)
        if lane < Int32(world):
            word = words[k]
            count_lo = Int32(word & Int64(0xFFFF))
            count_hi = Int32((word >> Int64(16)) & Int64(0xFFFF))
            if cutlass.const_expr(ring is not None):
                ring_position = (lane - local_rank + Int32(world)) % Int32(world)
                ring[2 * k, ring_position] = count_lo
                ring[2 * k + 1, ring_position] = count_hi
        total_lo = cute.arch.warp_reduction_sum(count_lo)
        total_hi = cute.arch.warp_reduction_sum(count_hi)
        if lane == Int32(0):
            sums[2 * k] = total_lo
            sums[2 * k + 1] = total_hi
    cute.arch.sync_warp()


# ----- Workspace -----


_stock_register_router_workspace = _MetadataPushRouter._register_router_workspace
_stock_register_smem_regions = TokenCommNonDeterministic.register_smem_regions


def _register_router_workspace(self, workspace) -> None:
    _stock_register_router_workspace(self, workspace)
    world = self.world_size
    experts = self.experts_per_rank
    workspace.register(_EPOCH, cutlass.Int32, (1,), buffer_space="local", reset="zero_on_first_allocate")
    workspace.register(
        _COUNTS,
        cutlass.Int64,
        (world * _count_row_words(self),),
        buffer_space="shared",
        reset="zero_on_first_allocate",
    )
    if _mode == "full":
        workspace.register(
            _ROWS,
            cutlass.Int64,
            (world * experts * self.max_tokens_per_rank,),
            buffer_space="shared",
            reset="zero_on_first_allocate",
        )
        if self.apply_topk_at_fc1:
            workspace.register(
                _ROW_SCORES,
                cutlass.Int64,
                (world * experts * self.max_tokens_per_rank,),
                buffer_space="shared",
                reset="zero_on_first_allocate",
            )
    else:
        workspace.register(
            _POOL_ROWS,
            cutlass.Int64,
            (self.worst_case_token_count,),
            buffer_space="shared",
            reset="zero_on_first_allocate",
        )
        if self.apply_topk_at_fc1:
            workspace.register(
                _POOL_SCORES,
                cutlass.Int64,
                (self.worst_case_token_count,),
                buffer_space="shared",
                reset="zero_on_first_allocate",
            )
        workspace.register(_PUSHES_DONE, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset")
    workspace.register(
        _SCHED_SIZES, cutlass.Int32, (self.promised_launchable_sm_count * experts,), buffer_space="local"
    )


def _register_smem_regions(self, workspace) -> None:
    _stock_register_smem_regions(self, workspace)
    if _mode == "full":
        workspace.register_tensor(
            _RING_SMEM,
            cutlass.Int32,
            (self.experts_per_rank, self.world_size),
            stride=(self.world_size, 1),
            byte_alignment=16,
        )


# ----- Router -----


@cute.jit
def _send_counts(self, histogram: cute.Tensor, tag: Int32) -> None:
    # Counts mode: thread i sends count word (destination, k) of this rank's whole row; zero counts too,
    # so every word carries this launch's tag.
    block_thread_count = self.router_warps_per_cta * 32
    row_words = _count_row_words(self)
    counts_address = self._device_workspace.ptr(_COUNTS).toint()
    own_row = Int64(Int32(self._router_local_rank) * Int32(row_words)) * Int64(8)
    total_words = self.world_size * row_words
    for word_round in cutlass.range_constexpr(ceil_div(total_words, block_thread_count)):
        word_idx = Int32(word_round * block_thread_count) + self._router_thread_idx
        if word_idx < Int32(total_words):
            destination_rank = word_idx // Int32(row_words)
            k = word_idx % Int32(row_words)
            expert = Int32(2) * k
            low = histogram[expert] | (histogram[expert + Int32(1)] << Int32(16))
            peer_offset = self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
            _st_relaxed_sys_b64(
                counts_address + peer_offset + own_row + Int64(k) * Int64(8), _tagged_word(tag, low)
            )


@cute.jit
def _send_expert_block(self, topk_indices, topk_scores, smem_base: cute.Pointer) -> None:
    """Full mode: CTA c sends the counts and routes of global experts [16c, 16c + 16), all to one rank.

    Every CTA reads all routes and numbers its own experts' routes with shared atomics; a route's
    slot is [src][local expert][that number]. No CTA waits for another CTA or for a peer.
    """
    block_thread_count = self.router_warps_per_cta * 32
    experts_per_cta = self.router_warps_per_cta
    experts = self.experts_per_rank
    local_rank = Int32(self._router_local_rank)
    tag = _tag(self._device_workspace)
    # After the epoch read: each later tagged store of this thread is a release pattern
    # covering the payload rows earlier kernels wrote.
    cute.arch.fence_acq_rel_sys()
    first_expert = self._router_linear_cta_idx * Int32(experts_per_cta)
    destination_rank = first_expert // Int32(experts)
    peer_offset = self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
    rows_address = self._device_workspace.ptr(_ROWS).toint() + peer_offset
    if cutlass.const_expr(self.apply_topk_at_fc1):
        scores_address = self._device_workspace.ptr(_ROW_SCORES).toint() + peer_offset
        scores_flat = cute.make_tensor(topk_scores.iterator, cute.make_layout((self.max_tokens_per_rank * self.topk,)))
    histogram = self._router_smem_workspace.tensor(self.router_data_histogram_region, smem_base)
    if self._router_thread_idx < Int32(experts_per_cta):
        histogram[self._router_thread_idx] = Int32(0)
    cute.arch.sync_threads()

    route_total = self.max_tokens_per_rank * self.topk
    route_rounds = ceil_div(route_total, block_thread_count)
    topk_flat = cute.make_tensor(topk_indices.iterator, cute.make_layout((route_total,)))
    # Number this block's routes (slot -1: not this block's), then counts, then rows: the destination
    # learns its pool layout before the rows land.
    iket.range_push("router.bfc_number")
    slots = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)
    experts_of_route = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)
    for route_round in cutlass.range_constexpr(route_rounds):
        slots[route_round] = Int32(-1)
        experts_of_route[route_round] = Int32(0)
        route = Int32(route_round * block_thread_count) + self._router_thread_idx
        if route < Int32(route_total):
            expert = Int32(topk_flat[route])
            if (expert >= first_expert) & (expert < first_expert + Int32(experts_per_cta)) & (
                expert < Int32(self.expert_count)
            ):
                experts_of_route[route_round] = expert
                slots[route_round] = Int32(
                    cute.arch.atomic_add(histogram.iterator + (expert - first_expert), Int32(1), sem="relaxed", scope="cta")
                )
                if cutlass.const_expr(_debug):
                    # Slots hold max_tokens_per_rank routes per (source, expert): top-k ids must be unique per token.
                    if slots[route_round] >= Int32(self.max_tokens_per_rank):
                        cute.printf("MEGA_MOE_BFC slot overflow: expert {} slot {}", expert, slots[route_round])
                        _trap()
    cute.arch.sync_threads()
    iket.range_pop()

    # Zero counts too, so every word carries this launch's tag.
    iket.range_push("router.bfc_counts")
    if self._router_thread_idx < Int32(experts_per_cta // 2):
        k = self._router_thread_idx
        low = histogram[Int32(2) * k] | (histogram[Int32(2) * k + Int32(1)] << Int32(16))
        word_idx = local_rank * Int32(experts // 2) + (first_expert - destination_rank * Int32(experts)) // Int32(2) + k
        _st_relaxed_sys_b64(
            self._device_workspace.ptr(_COUNTS).toint() + peer_offset + Int64(word_idx) * Int64(8),
            _tagged_word(tag, low),
        )
    iket.range_pop()

    iket.range_push("router.bfc_rows")
    for route_round in cutlass.range_constexpr(route_rounds):
        if slots[route_round] >= Int32(0):
            route = Int32(route_round * block_thread_count) + self._router_thread_idx
            local_expert = experts_of_route[route_round] - destination_rank * Int32(experts)
            slot_offset = (
                Int64(local_rank * Int32(experts) + local_expert) * Int64(self.max_tokens_per_rank)
                + Int64(slots[route_round])
            ) * Int64(8)
            _st_relaxed_sys_b64(
                rows_address + slot_offset,
                _tagged_word(tag, _metadata_low(route // Int32(self.topk), route % Int32(self.topk), local_rank)),
            )
            if cutlass.const_expr(self.apply_topk_at_fc1):
                _st_relaxed_sys_b64(scores_address + slot_offset, _tagged_word(tag, _float_bits(scores_flat[route])))
    iket.range_pop()


@cute.jit
def _router_single_cta(self, topk_indices, topk_scores, smem_base: cute.Pointer) -> None:
    _check(self)
    _log_once(
        ("router", _mode, self.world_size),
        f"MEGA_MOE_BFC router: mode={_mode} (EP size {self.world_size}, {self.experts_per_rank} experts per rank).",
    )
    if cutlass.const_expr(_mode == "full"):
        if self._router_linear_cta_idx < Int32(self.router_push_cta_count):
            _send_expert_block(self, topk_indices, topk_scores, smem_base)
    else:
        # Counts mode: the data CTA; the helper CTA has nothing to do (no peer sizes to wait for, no push table).
        if self._router_linear_cta_idx < Int32(self.router_data_cta_count):
            block_thread_count = self.router_warps_per_cta * 32
            tag = _tag(self._device_workspace)
            # After the epoch read: each later tagged store of this thread is a release pattern
            # covering the payload rows earlier kernels wrote.
            cute.arch.fence_acq_rel_sys()
            histogram = self._router_smem_workspace.tensor(self.router_data_histogram_region, smem_base)
            for zero_round in cutlass.range_constexpr(ceil_div(self.expert_count_with_trash, block_thread_count)):
                expert = Int32(zero_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_with_trash):
                    histogram[expert] = Int32(0)

            iket.range_push("router.histogram")
            expert_registers, score_registers = self._load_router_inputs(topk_indices, topk_scores)
            cute.arch.sync_threads()
            within_expert_indices = self._build_histogram(expert_registers, histogram)
            iket.range_pop()

            iket.range_push("router.bfc_counts")
            _send_counts(self, histogram, tag)
            iket.range_pop()

            # The stock sort and dump, without the size broadcast.
            iket.range_push("router.sort")
            trash_bucket = self.expert_count_padded
            prefix = self._router_smem_workspace.tensor(self.router_data_prefix_region, smem_base)
            warp_totals = self._router_smem_workspace.tensor(self.router_data_warp_totals_region, smem_base)
            sorted_elements = self._router_smem_workspace.tensor(self.router_data_sorted_region, smem_base)
            total_valid_routes = smem_exclusive_prefix(
                cute.make_tensor(histogram.iterator, cute.make_layout((self.expert_count_padded,))),
                cute.make_tensor(prefix.iterator, cute.make_layout((self.expert_count_padded,))),
                warp_totals,
                block_thread_count,
                self._router_thread_idx,
                self._router_lane_idx,
                self._router_warp_idx,
            )
            if self._router_thread_idx == Int32(0):
                prefix[trash_bucket] = total_valid_routes
            source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
            for expert_round in cutlass.range_constexpr(ceil_div(self.expert_count_padded, block_thread_count)):
                expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_padded):
                    source_expert_base[expert] = prefix[expert]
            cute.arch.sync_threads()
            self._sort_router_elements(
                expert_registers, within_expert_indices, score_registers, sorted_elements, prefix, topk_indices.dtype
            )
            cute.arch.sync_threads()
            self._dump_contiguous_router_output(sorted_elements, total_valid_routes)
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.atomic_add(
                    self._device_workspace.ptr(self.sorted_metadata_ready_region), Int32(1), sem="release", scope="gpu"
                )
            iket.range_pop()


@cute.jit
def _router_push_metadata(self) -> None:
    # Full mode: the data CTA sent every route already.
    if cutlass.const_expr(_mode == "counts"):
        _push_placed_routes(self)


@cute.jit
def _push_placed_routes(self) -> None:
    """Counts mode: the tagged dispatch push, placing routes from the count words."""
    tag = _tag(self._device_workspace)
    # After the epoch read, before any tagged word of this thread (see _router_single_cta).
    cute.arch.fence_acq_rel_sys()
    lane = self._router_lane_idx
    world = self.world_size
    experts = self.experts_per_rank
    row_words = _count_row_words(self)
    padding = Int32(self.token_padding_block)
    local_rank = Int32(self._router_local_rank)
    if self._router_thread_idx == Int32(0):
        sorted_metadata_ready = self._device_workspace.ptr(self.sorted_metadata_ready_region)
        while cute.arch.load(sorted_metadata_ready, Int32, sem="acquire", scope="gpu") != Int32(
            self.router_data_cta_count
        ):
            nanosleep(150)
    cute.arch.sync_threads()

    global_expert = self._router_linear_cta_idx * Int32(self.router_warps_per_cta) + self._router_warp_idx
    if global_expert < Int32(self.expert_count):
        destination_rank = global_expert // Int32(experts)
        destination_begin_expert = destination_rank * Int32(experts)
        local_ring_position = (local_rank - destination_rank + Int32(world)) % Int32(world)
        lane_ring_position = (lane - destination_rank + Int32(world)) % Int32(world)
        counts_address = self._device_workspace.ptr(_COUNTS).toint()
        pool_base = Int32(0)
        ring_offset = Int32(0)
        route_count = Int32(0)
        words = cute.make_rmem_tensor((experts // 2,), cutlass.Int64)
        for k in cutlass.range_constexpr(experts // 2):
            words[k] = Int64(0)
        if lane < Int32(world):
            _wait_words(
                words,
                counts_address + (Int64(lane) * Int64(row_words) + Int64(destination_begin_expert // Int32(2))) * Int64(8),
                tag,
                experts // 2,
            )
        for k in cutlass.range_constexpr(experts // 2):
            count_lo = Int32(0)
            count_hi = Int32(0)
            if lane < Int32(world):
                word = words[k]
                count_lo = Int32(word & Int64(0xFFFF))
                count_hi = Int32((word >> Int64(16)) & Int64(0xFFFF))
            expert_lo = destination_begin_expert + Int32(2 * k)
            total_lo = cute.arch.warp_reduction_sum(count_lo)
            total_hi = cute.arch.warp_reduction_sum(count_hi)
            if expert_lo < global_expert:
                pool_base = pool_base + (total_lo + padding - Int32(1)) // padding * padding
            if expert_lo + Int32(1) < global_expert:
                pool_base = pool_base + (total_hi + padding - Int32(1)) // padding * padding
            own = Int32(0)
            if expert_lo == global_expert:
                own = count_lo
            if expert_lo + Int32(1) == global_expert:
                own = count_hi
            earlier = Int32(0)
            if (lane < Int32(world)) & (lane_ring_position < local_ring_position):
                earlier = own
            ring_offset = ring_offset + cute.arch.warp_reduction_sum(earlier)
            mine = Int32(0)
            if lane == local_rank:
                mine = own
            route_count = route_count + cute.arch.warp_reduction_sum(mine)
        destination_begin = pool_base + ring_offset

        source_begin = self._device_workspace.tensor(self.source_expert_base_region)[global_expert]
        peer_offset = self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
        source_metadata = self._device_workspace.ptr(self.sorted_metadata_region)
        rows_address = self._device_workspace.ptr(_POOL_ROWS).toint() + peer_offset
        if cutlass.const_expr(self.apply_topk_at_fc1):
            source_scores = self._device_workspace.ptr(self.sorted_scores_region)
            scores_address = self._device_workspace.ptr(_POOL_SCORES).toint() + peer_offset
        for route_round in cutlass.range((route_count + Int32(31)) // Int32(32), unroll=1):
            route = Int32(route_round) * Int32(32) + lane
            if route < route_count:
                source_position = source_begin + route
                destination_offset = Int64(destination_begin + route) * Int64(8)
                metadata = cute.arch.load(source_metadata + source_position, cutlass.Int64)
                low = _metadata_low(
                    Int32(metadata & Int64(0xFFFF)),
                    Int32((metadata >> Int64(32)) & Int64(0xFF)),
                    Int32((metadata >> Int64(48)) & Int64(0xFF)),
                )
                if cutlass.const_expr(self.apply_topk_at_fc1):
                    _st_relaxed_sys_b64(
                        scores_address + destination_offset,
                        _tagged_word(tag, _float_bits(cute.arch.load(source_scores + source_position, cutlass.Float32))),
                    )
                _st_relaxed_sys_b64(rows_address + destination_offset, _tagged_word(tag, low))

    # The tail resets sorted_metadata_ready: it waits until every push CTA is past its read.
    cute.arch.sync_threads()
    if self._router_thread_idx == Int32(0):
        red_add_release_gpu_s32(self._device_workspace.ptr(_PUSHES_DONE), Int32(1))


# ----- Main kernel -----


@cute.jit
def _local_expert_sizes(self, device_workspace, local_rank: Int32) -> cute.Tensor:
    # The scheduler warp's own row: it writes and reads it, no other CTA touches it.
    row = device_workspace.ptr(_SCHED_SIZES) + self._linear_cta_idx * Int32(self.experts_per_rank)
    return cute.make_tensor(row, cute.make_layout((self.experts_per_rank,)))


@cute.jit
def _wait_for_sizes_ready(self, device_workspace, sleep_cycles: int = 1000) -> None:
    # Called by the scheduler warp only (token-in has its own wait).
    thread_idx, _, _ = cute.arch.thread_idx()
    _gather_counts(
        self,
        device_workspace,
        _tag(device_workspace),
        self._local_rank,
        _local_expert_sizes(self, device_workspace, self._local_rank),
        None,
        thread_idx % Int32(32),
    )


@cute.jit
def _token_in(self, smem_workspace, smem_base: cute.Pointer) -> None:
    """Token-in: one warp waits for the counts; each pull then waits for its own row's word."""
    _check_main(self)
    _log_once(
        ("token_in", _mode, self.world_size),
        f"MEGA_MOE_BFC token-in: mode={_mode} poll_ns={_poll_ns} debug={_debug} proxy_fence={_proxy_fence} "
        f"(EP size {self.world_size}, {self.max_tokens_per_rank} tokens per rank).",
    )
    transfer_warp_idx = self._transfer_warp_idx
    lane_idx = self._lane_idx
    world = self.world_size
    experts = self.experts_per_rank
    local_rank = self._local_rank
    tag = _tag(self._device_workspace)
    owned_sizes = smem_workspace.tensor(self.expert_sizes_smem_region, smem_base)
    ring = None
    if cutlass.const_expr(_mode == "full"):
        ring = smem_workspace.tensor(_RING_SMEM, smem_base)

    iket.range_push("token_in.bfc_counts")
    if transfer_warp_idx == Int32(0):
        _gather_counts(self, self._device_workspace, tag, local_rank, owned_sizes, ring, lane_idx)
    pipeline.NamedBarrier(
        barrier_id=self.token_in_size_barrier_id, num_threads=self.transfer_thread_count
    ).arrive_and_wait()
    iket.range_pop()

    iket.range_push("token_in.pull_payload")
    global_warp_idx = self._linear_cta_idx * Int32(self.transfer_warp_count) + transfer_warp_idx
    global_warp_count = Int32(self.promised_launchable_sm_count * self.transfer_warp_count)
    pool_metadata_address = self._router.token_src_metadata_pointer(self._device_workspace).toint()
    if cutlass.const_expr(_mode == "full"):
        rows_address = self._device_workspace.ptr(_ROWS).toint()
        if cutlass.const_expr(self.apply_topk_at_fc1):
            row_scores_address = self._device_workspace.ptr(_ROW_SCORES).toint()
    else:
        rows_address = self._device_workspace.ptr(_POOL_ROWS).toint()
        if cutlass.const_expr(self.apply_topk_at_fc1):
            row_scores_address = self._device_workspace.ptr(_POOL_SCORES).toint()
    if cutlass.const_expr(self.apply_topk_at_fc1):
        pool_scores_address = self._router.fc1_topk_scores_tensor(self._device_workspace).iterator.toint()

    token_in_mbarriers = smem_workspace.ptr(self.token_in_mbarrier_region, smem_base)
    token_in_activation = smem_workspace.tensor(self.token_in_activation_smem_region, smem_base)
    token_in_sf = smem_workspace.tensor(self.token_in_sf_smem_region, smem_base)
    warp_mbarrier = token_in_mbarriers + transfer_warp_idx
    warp_activation_stage = token_in_activation[transfer_warp_idx, None]
    warp_sf_stage = token_in_sf[transfer_warp_idx, (None, None)]
    if lane_idx == Int32(0):
        cute.arch.mbarrier_init(warp_mbarrier, 1)
    cute.arch.sync_warp()

    fc1_activation_pointer = self._device_workspace.ptr(self.fc1_activation_region)
    fc1_activation_sf = self.fc1_activation_sf_tensor(self._device_workspace)
    fc1_ready_counter = self._device_workspace.ptr(self.fc1_ready_region)
    activation_bytes = cute.cosize(warp_activation_stage) * int(self.activation_dtype.width) // 8
    activation_sf_bytes = cute.cosize(warp_sf_stage) * int(self.activation_sf_dtype.width) // 8
    sf_copy_elements = 4
    source_sf_vectors = cute.zipped_divide(cute.slice_(warp_sf_stage, (0, None)), (sf_copy_elements,))
    sf_copy_atom = _copy_atom(self.activation_sf_dtype, sf_copy_elements * int(self.activation_sf_dtype.width))
    padding = Int32(self._router.token_padding_block)

    next_dense_token = global_warp_idx
    expert_valid_begin = Int32(0)
    expert_pool_begin = Int32(0)
    expert_sf_begin = Int32(0)
    expert_ready_slot_begin = Int32(0)
    pull_phase = Int32(0)
    flag_tracker = make_flag_batch_tracker(
        use_async=self.token_in_flag_batch == 1,
        flag_address=Int64(0),
        accumulated_flags=Int32(0),
        phase=Int32(0),
        thread_idx=lane_idx,
    )

    local_expert = Int32(0)
    while local_expert < Int32(experts):
        expert_token_count = owned_sizes[local_expert]
        expert_valid_end = expert_valid_begin + expert_token_count
        pull_count = Int32(0)
        if next_dense_token < expert_valid_end:
            pull_count = (expert_valid_end - next_dense_token + global_warp_count - Int32(1)) // global_warp_count

        for pull_round in cutlass.range(pull_count, unroll=1):
            dense_token_idx = next_dense_token + Int32(pull_round) * global_warp_count
            token_in_expert = dense_token_idx - expert_valid_begin
            pool_token_idx = expert_pool_begin + token_in_expert
            sf_token_idx = expert_sf_begin + token_in_expert
            ready_slot_idx = expert_ready_slot_begin + token_in_expert // Int32(self.tokens_per_fc1_ready_slot)

            row_index = Int64(pool_token_idx)
            if cutlass.const_expr(_mode == "full"):
                # The stock pool order: sources in ring order from this rank, then the within-expert index.
                ring_begin = Int32(0)
                ring_position = Int32(0)
                slot = Int32(0)
                for k in cutlass.range_constexpr(world):
                    count = ring[local_expert, k]
                    if (token_in_expert >= ring_begin) & (token_in_expert < ring_begin + count):
                        ring_position = Int32(k)
                        slot = token_in_expert - ring_begin
                    ring_begin = ring_begin + count
                source_rank = (local_rank + ring_position) % Int32(world)
                row_index = (
                    Int64(source_rank * Int32(experts) + local_expert) * Int64(self.max_tokens_per_rank)
                    + Int64(slot)
                )
            word = _poll(rows_address + row_index * Int64(8), tag)
            metadata = _decode_metadata(word)
            # Epilogue (token back) reads the stock record of each pool row. The consumed word is
            # cleared, so no slot can hold a stale word whose tag the epoch wraps back to.
            with cute.arch.elect_one():
                stg_b64(
                    pool_metadata_address + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes), metadata.pack()
                )
                stg_b64(rows_address + row_index * Int64(8), Int64(0))
            if cutlass.const_expr(self.apply_topk_at_fc1):
                score_word = _poll(row_scores_address + row_index * Int64(8), tag)
                with cute.arch.elect_one():
                    stg_b64(row_scores_address + row_index * Int64(8), Int64(0))
                    cute.arch.store(
                        cute.make_ptr(
                            cutlass.Int32,
                            pool_scores_address + Int64(pool_token_idx) * Int64(4),
                            AddressSpace.gmem,
                            assumed_align=4,
                        ),
                        Int32(score_word & Int64(0xFFFFFFFF)),
                    )

            peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), metadata.src_rank, Int64(0))
            remote_activation_address = (
                self._token_comm_args.activation.iterator.toint()
                + peer_offset
                + Int64(metadata.src_token) * Int64(self.bytes_per_token)
            )
            remote_sf = cute.make_tensor(
                cute.make_ptr(
                    self._token_comm_args.activation_sf.dtype,
                    self._token_comm_args.activation_sf.iterator.toint() + peer_offset,
                    AddressSpace.gmem,
                    assumed_align=(self._token_comm_args.activation_sf.iterator.max_alignment),
                ),
                self._token_comm_args.activation_sf.layout,
            )
            remote_sf_row = remote_sf[Int64(metadata.src_token), None]

            with cute.arch.elect_one():
                # The tag was read by the generic proxy; the payload is read by TMA (async proxy).
                if cutlass.const_expr(_proxy_fence):
                    _fence_proxy_async_global()
                cute.arch.mbarrier_arrive_and_expect_tx(warp_mbarrier, Int32(activation_bytes + activation_sf_bytes))
                tma_load_1d(
                    warp_activation_stage.iterator,
                    Int64(remote_activation_address),
                    warp_mbarrier,
                    Int32(activation_bytes),
                )
                tma_load_1d(warp_sf_stage.iterator, remote_sf_row.iterator, warp_mbarrier, Int32(activation_sf_bytes))
            cute.arch.sync_warp()
            cute.arch.mbarrier_wait(warp_mbarrier, pull_phase)

            destination_activation = cute.make_ptr(
                self.activation_dtype,
                fc1_activation_pointer.toint() + Int64(pool_token_idx) * Int64(self.bytes_per_token),
                AddressSpace.gmem,
                assumed_align=16,
            )
            with cute.arch.elect_one():
                cp_async_bulk_s2g(destination_activation, warp_activation_stage.iterator, Int32(activation_bytes))
            cute.arch.sync_warp()
            cute.arch.cp_async_bulk_commit_group()

            destination_sf_row = fc1_activation_sf[Int64(sf_token_idx), ((None, None), None)]
            destination_sf_values = cute.group_modes(cute.slice_(destination_sf_row, (0, None, None)), 0, 2)
            destination_sf_vectors = cute.zipped_divide(destination_sf_values, (sf_copy_elements,))
            sf_vector_count = cute.size(destination_sf_vectors, mode=[1])
            for sf_round in cutlass.range_constexpr(ceil_div(sf_vector_count, 32)):
                sf_vector_idx = Int32(sf_round * 32) + lane_idx
                if sf_vector_idx < Int32(sf_vector_count):
                    cute.copy(
                        sf_copy_atom,
                        source_sf_vectors[None, sf_vector_idx],
                        destination_sf_vectors[None, sf_vector_idx],
                    )

            cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
            ready_address = (fc1_ready_counter + ready_slot_idx).toint()
            flag_tracker = flag_tracker.accumulate(Int32(0), self.token_in_flag_batch, ready_address)
            cute.arch.sync_warp()
            pull_phase = pull_phase ^ Int32(1)

        next_dense_token = next_dense_token + pull_count * global_warp_count
        expert_valid_begin = expert_valid_end
        expert_pool_begin = expert_pool_begin + (expert_token_count + padding - Int32(1)) // padding * padding
        expert_sf_begin = expert_sf_begin + (
            (expert_token_count + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)
        ) * Int32(self.sf_padding_block)
        expert_ready_slot_begin = expert_ready_slot_begin + (
            (expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(self.tokens_per_fc1_ready_slot)
        )
        local_expert = local_expert + Int32(1)

    flag_tracker.fire()
    cute.arch.sync_warp()
    iket.range_pop()


@cute.jit
def _reset_tail(self) -> None:
    transfer_thread_idx = self._transfer_warp_idx * Int32(32) + self._lane_idx
    if cutlass.const_expr(_mode == "counts"):
        # The tail's grid sync holds every CTA behind CTA 0, so the reset follows this wait.
        iket.range_push("tail.bfc_wait_pushes")
        if self._linear_cta_idx == Int32(0):
            if transfer_thread_idx == Int32(0):
                while cute.arch.load(
                    self._device_workspace.ptr(_PUSHES_DONE), Int32, sem="acquire", scope="gpu"
                ) != Int32(self.router_push_cta_count):
                    nanosleep(32)
        iket.range_pop()
    _inner_reset_tail(self)
    # After the tail's last NVLink barrier every peer is done with this launch's words.
    iket.range_push("tail.bfc_advance_epoch")
    if self._linear_cta_idx == Int32(0):
        if transfer_thread_idx == Int32(0):
            epoch_pointer = self._device_workspace.ptr(_EPOCH)
            next_epoch = cute.arch.load(epoch_pointer, Int32, sem="relaxed", scope="gpu") + Int32(1)
            if next_epoch == Int32(-1):
                next_epoch = Int32(0)
            cute.arch.store(epoch_pointer, next_epoch, sem="relaxed", scope="gpu")
    iket.range_pop()


# ----- Install -----


def pinned_sha256() -> dict:
    out = {}
    for name in PINNED_SHA256:
        with open(importlib.import_module(name).__file__, "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()
    return out


def install(mode: str, poll_ns: int, debug: bool, proxy_fence: bool = True) -> None:
    """Patch the kernel classes once per process; after every other option, since it wraps the installed tail."""
    global _mode, _poll_ns, _debug, _proxy_fence, _inner_reset_tail
    want = (mode, poll_ns, debug, proxy_fence)
    if _mode is not None:
        if (_mode, _poll_ns, _debug, _proxy_fence) != want:
            raise RuntimeError(f"MEGA_MOE_BFC is installed as {(_mode, _poll_ns, _debug, _proxy_fence)}, not {want}")
        return
    found = pinned_sha256()
    if found != PINNED_SHA256:
        raise RuntimeError(f"MEGA_MOE_BFC is written against FlashInfer 0.7.3's kernel files {PINNED_SHA256}; found {found}")
    _mode, _poll_ns, _debug, _proxy_fence = want
    _inner_reset_tail = TokenCommNonDeterministic.reset_tail
    _MetadataPushRouter._register_router_workspace = _register_router_workspace
    _MetadataPushRouter._router_single_cta = _router_single_cta
    _MetadataPushRouter._router_push_metadata = _router_push_metadata
    TokenCommNonDeterministic.register_smem_regions = _register_smem_regions
    TokenCommNonDeterministic.local_expert_sizes = _local_expert_sizes
    TokenCommNonDeterministic.wait_for_sizes_ready = _wait_for_sizes_ready
    TokenCommNonDeterministic.token_in = _token_in
    TokenCommNonDeterministic.reset_tail = _reset_tail
