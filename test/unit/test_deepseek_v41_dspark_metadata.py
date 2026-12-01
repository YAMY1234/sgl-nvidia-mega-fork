# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU coverage of captured snapshots, phase order, joins and relay ownership."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

host = pytest.importorskip("sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding")
if not hasattr(host, "GraphMetadataView"):
    pytest.skip("SGLang has no DSpark metadata phase view", allow_module_level=True)

from sgl_nvidia_mega.deepseek_v41.dspark import metadata
from sgl_nvidia_mega.deepseek_v41.dspark.forked_metadata_prep import MetadataPrepFork
from sgl_nvidia_mega.deepseek_v41.dspark.verify import VerifyEpilogue


class Snapshot:
    def __init__(self):
        self.core_attn_metadata = NS(swa_out_cache_loc=None)
        self.indexer_metadata = self.c1_indexer_metadata = self.c2_indexer_metadata = (
            None
        )

    def copy_(self, other):
        self.core_attn_metadata = other.core_attn_metadata


def _phase(monkeypatch):
    monkeypatch.setattr(
        metadata, "read_ragged_verify_mode", lambda: metadata.RaggedVerifyMode.STATIC
    )
    monkeypatch.setattr(metadata, "get_parallel", lambda: NS(attn_cp_size=1))
    backend = NS(
        max_kv_len=8192,
        is_draft_runner=False,
        needs_cpu_seq_lens=False,
        trtllm_attn=False,
        online_c128_mtp=NS(enabled=lambda: False, state_slot_offset=lambda: 0),
        token_to_kv_pool=NS(
            request_window=None,
            swa_req_ring_size=None,
            translate_loc_from_full_to_swa=lambda x: x + 100,
        ),
        init_forward_metadata_target_verify=lambda **kw: kw,
        make_forward_metadata_from_raw_verify=lambda **kw: Snapshot(),
        forward_metadata=None,
        tail_forward_metadata=object(),
    )
    fb = NS(
        seq_lens=torch.tensor([3, 5]),
        req_pool_indices=torch.tensor([1, 2]),
        out_cache_loc=torch.arange(6),
        positions=torch.arange(6),
        seq_lens_cpu=None,
    )
    state = NS(
        device="cpu", host_metadata=False, targets={}, target_buckets={}, early=None
    )
    adapter = metadata.TargetMetadataAdapter(state)

    def install(snapshot, *, tail_metadata=None):
        backend.forward_metadata = snapshot
        backend.tail_forward_metadata = tail_metadata

    view = NS(
        attention_variant="candidate_filtered",
        padded_bs=2,
        raw_bs=2,
        captured_req_width=3,
        buffers=NS(out_cache_loc=torch.arange(12) + 20),
        record_metadata_done=Mock(),
        build_replay_view=lambda: NS(**vars(fb)),
    )
    phase = host.GraphMetadataPhase(
        host.GraphKey(1, "target", ("size", 2)), backend, fb, install, view
    )
    return state, adapter, phase


def test_capture_uses_its_actual_backend_and_restores_full_after_warmup(monkeypatch):
    state, adapter, phase = _phase(monkeypatch)
    stock = Mock(side_effect=AssertionError("early capture repeated stock prep"))
    adapter.capture(phase, stock)
    captured = phase.backend.forward_metadata
    assert captured is adapter._captured
    assert phase.backend.tail_forward_metadata is None

    def warmup():
        phase.backend.forward_metadata = "raw restored by stock"

    adapter.post_warmup(phase, warmup)
    assert phase.backend.forward_metadata is captured
    adapter.record(phase, stock)
    phase.runner.record_metadata_done.assert_called_once()
    stock.assert_not_called()


def test_refresh_preserves_the_captured_swa_tensor_address(monkeypatch):
    _, adapter, phase = _phase(monkeypatch)
    adapter.capture(phase, Mock())
    captured = adapter._captured
    swa = captured.core_attn_metadata.swa_out_cache_loc
    address = swa.data_ptr()
    adapter._install_early_verify_metadata({}, torch.arange(6) + 17)
    assert adapter._captured is captured
    assert captured.core_attn_metadata.swa_out_cache_loc is swa
    assert swa.data_ptr() == address
    assert torch.equal(swa, torch.arange(6, dtype=torch.int32) + 117)


def test_replay_defers_metadata_until_after_input_fill(monkeypatch):
    _, adapter, phase = _phase(monkeypatch)
    adapter.capture(phase, Mock())
    reads = []

    def run(builder, fb, key):
        reads.append(fb.seq_lens.clone())
        builder.forward_metadata = adapter._captured

    adapter.glue = NS(is_captured=lambda key: False, run=run)
    result = adapter.replay_prepare(phase, Mock(side_effect=AssertionError("stock")))
    assert reads == []
    phase.forward_batch.seq_lens.add_(9)
    result.prepare_metadata()
    assert torch.equal(reads[0], torch.tensor([12, 14]))


@pytest.mark.parametrize("early_variant", [False, True])
def test_uncaptured_glue_uses_registry_cache_location_storage(
    monkeypatch, early_variant
):
    _, adapter, phase = _phase(monkeypatch)
    phase.runner.attention_variant = (
        "candidate_filtered" if early_variant else "default"
    )
    phase.runner.raw_bs = 1
    adapter.capture(phase, lambda: phase.install_metadata(Snapshot()))
    live = phase.forward_batch.out_cache_loc
    num_tokens = phase.runner.padded_bs * phase.runner.captured_req_width
    static = phase.runner.buffers.out_cache_loc[:num_tokens]
    addresses = {}

    def record_storage(stage, out_cache_loc):
        addresses[stage] = (out_cache_loc.data_ptr(), out_cache_loc.shape)

    def run(builder, fb, key):
        record_storage("glue", fb.out_cache_loc)
        builder.init_forward_metadata_out_graph(fb)

    if early_variant:

        def prepare_verify(**kwargs):
            record_storage("builder", kwargs["out_cache_loc"])
            return {}

        install = adapter._install_early_verify_metadata

        def install_verify(raw_metadata, out_cache_loc):
            record_storage("install", out_cache_loc)
            install(raw_metadata, out_cache_loc)

        phase.backend.init_forward_metadata_target_verify = prepare_verify
        monkeypatch.setattr(adapter, "_install_early_verify_metadata", install_verify)
    else:

        def prepare_metadata(fb):
            record_storage("builder", fb.out_cache_loc)
            phase.backend.forward_metadata = Snapshot()

        phase.backend.init_forward_metadata_out_graph = prepare_metadata

    adapter.glue = NS(is_captured=lambda key: False, run=run)
    adapter.replay_prepare(
        phase, Mock(side_effect=AssertionError("stock"))
    ).prepare_metadata()

    stages = ("glue", "builder", "install") if early_variant else ("glue", "builder")
    assert addresses == {stage: (static.data_ptr(), static.shape) for stage in stages}
    assert static.data_ptr() != live.data_ptr()
    assert phase.forward_batch.out_cache_loc is live
    if early_variant:
        assert torch.equal(
            adapter._captured.core_attn_metadata.swa_out_cache_loc,
            (static + 100).to(torch.int32),
        )


def test_taken_early_stage_skips_only_its_four_slots(monkeypatch):
    state, adapter, phase = _phase(monkeypatch)
    adapter.capture(phase, Mock())
    state.early = NS(take=Mock(return_value=True), discard=Mock())
    adapter.glue = NS(is_captured=lambda key: True, reinstall=Mock())
    result = adapter.replay_prepare(phase, Mock())
    assert result.metadata_ready and result.early_staged
    assert result.skip_slots == metadata.STAGED_SLOTS
    assert result.prepare_metadata is None
    state.early.take.assert_called_once_with(
        key=phase.key, forward_batch=phase.forward_batch
    )
    state.early.discard.assert_not_called()


def test_mismatched_early_stage_is_discarded_before_refill(monkeypatch):
    state, adapter, phase = _phase(monkeypatch)
    adapter.capture(phase, Mock())
    state.early = NS(take=Mock(), discard=Mock())
    adapter.glue = NS(is_captured=lambda key: False)
    result = adapter.replay_prepare(phase, Mock())
    assert not result.metadata_ready
    assert not result.skip_slots
    assert result.prepare_metadata is not None
    state.early.discard.assert_called_once()


def test_fork_join_has_one_owner_and_is_consumed_once(monkeypatch):
    order = []
    current = NS(wait_event=lambda event: order.append("join"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    fork = MetadataPrepFork.__new__(MetadataPrepFork)
    fork._pending_join = object()
    assert fork.join()
    assert not fork.join()
    assert order == ["join"]


def test_lifecycle_joins_previous_writes_before_disarming():
    order = []
    state = metadata.MetadataState.__new__(metadata.MetadataState)
    state.draft_fork = NS(join=lambda: order.append("metadata_join"))
    state.early = NS(discard=lambda: order.append("early_discard"))
    state.deferred = NS(
        join_projection=lambda: order.append("projection_join"),
        join=lambda: order.append("kv_join"),
        disarm=lambda: order.append("disarm"),
    )
    state.finish()
    assert order == ["metadata_join", "early_discard", "projection_join", "kv_join"]
    order.clear()
    state.reset()
    assert order == [
        "metadata_join",
        "early_discard",
        "projection_join",
        "kv_join",
        "disarm",
    ]


def test_post_fold_scatter_uses_the_explicit_lease():
    epi = VerifyEpilogue.__new__(VerifyEpilogue)
    relay = NS(new_seq_lens=torch.full((5,), -1), output_tokens=torch.full((5,), -1))
    epi.future_relay = relay
    epi.new_seq_lens_buf = torch.tensor([8, 12])
    epi.bonus_buf = torch.tensor([21, 22])
    epi._scatter_future_relay(torch.tensor([3, 1]), 2)
    assert relay.new_seq_lens.tolist() == [-1, 12, -1, 8, -1]
    assert relay.output_tokens.tolist() == [-1, 22, -1, 21, -1]


def test_a_draft_without_the_join_offer_keeps_its_own_forward(monkeypatch):
    monkeypatch.setattr(
        metadata, "create_dsv41_candidate_graph_variants", lambda *a: None
    )
    draft = object()
    state = metadata.MetadataState(
        device="cpu",
        target_runner=object(),
        draft_built=draft,
        captured_req_width=3,
        unified_kv=False,
        host_metadata=False,
    )
    assert state.draft_built is draft
    assert state.draft_fork is None
    assert state.inputs_ready is None
