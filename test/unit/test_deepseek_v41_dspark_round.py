# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks for whole-round admission and phase order."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

host = pytest.importorskip("sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding")
if not hasattr(host, "DSparkAdmission"):
    pytest.skip("SGLang has no local DSpark admission", allow_module_level=True)

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts

from sgl_nvidia_mega.deepseek_v41.dspark import runtime


def _host_envs(monkeypatch, *, legacy=False):
    fields = {
        name: getattr(runtime.envs, name)
        for name in (
            "SGLANG_SIMULATE_ACC_LEN",
            "SGLANG_SIMULATE_ACC_GREEDY",
            "SGLANG_DSPARK_SIMULATE_FOLD",
        )
    }
    if legacy:
        fields["SGLANG_DSPARK_DEFER_CONTEXT_KV"] = NS(get=lambda: True)
    monkeypatch.setattr(runtime, "envs", NS(**fields))


def _batch(bs=2, *, mode=ForwardMode.DECODE, facts=None, **changes):
    return NS(
        **(
            dict(
                forward_mode=mode,
                sampling_info=NS(
                    facts=facts or SamplingFacts(all_greedy=True, any_greedy=True),
                    sampling_mask_batch_indices=None,
                ),
                batch_size=lambda: bs,
                can_run_decode_cuda_graph=True,
                has_grammar=False,
                return_logprob=False,
            )
            | changes
        )
    )


def _runtime():
    obj = runtime.DSparkRuntime.__new__(runtime.DSparkRuntime)
    obj.admission = host.DSparkAdmission(
        batch_sizes=frozenset({1, 2}), sampled_batch_sizes=frozenset({1, 2})
    )
    obj._build_refusal = ""
    obj._declines = set()
    obj._metadata = NS(device="cpu")
    obj._binding = NS(start_round=Mock())
    return obj


@pytest.mark.parametrize(
    "changes",
    [
        dict(bs=3),
        dict(mode=ForwardMode.IDLE),
        dict(mode=ForwardMode.EXTEND),
        dict(has_grammar=True),
        dict(return_logprob=True),
        dict(facts=SamplingFacts(logit_bias=True)),
        dict(facts=SamplingFacts(need_top_p=True)),
        dict(facts=SamplingFacts(seeded=True)),
        dict(facts=SamplingFacts(any_greedy=True)),
    ],
)
def test_decline_precedes_rng_mutation_and_phases(monkeypatch, changes):
    obj = _runtime()
    obj._round = Mock(side_effect=AssertionError("a declined round ran"))
    monkeypatch.setattr(runtime, "get_parallel", lambda: NS(tp_rank=0))
    before = torch.get_rng_state().clone()
    batch = _batch(**changes)
    original = vars(batch).copy()
    assert obj.decode_round(batch, on_publish=None, grammar_barrier=None) is None
    assert vars(batch) == original
    assert torch.equal(torch.get_rng_state(), before)
    obj._binding.start_round.assert_not_called()
    obj._round.assert_not_called()


def test_admission_starts_before_the_round():
    obj = _runtime()
    order = []
    obj._binding.start_round.side_effect = lambda: order.append("admit")
    obj._round = lambda *args, **kw: order.append("round") or "result"
    assert obj.decode_round(_batch(), on_publish=None, grammar_barrier=None) == "result"
    assert order == ["admit", "round"]


def test_capabilities_agree_without_rank_or_tensor_reads():
    obj = _runtime()
    for bs in range(1, 4):
        for greedy in (False, True):
            batch = _batch(
                bs, facts=SamplingFacts(all_greedy=greedy, any_greedy=greedy)
            )
            assert obj.admission.admits(batch) == (bs <= 2)
            assert obj.admission.admits(batch) == _runtime().admission.admits(batch)


def test_capture_chooses_one_tail_per_role():
    obj = _runtime()
    obj.graph_owners = host.GraphOwnerRegistry()
    tail = Mock()
    obj.graph_owners.set_stock_tail("draft", tail)
    obj._verify_epilogue = NS(capture_hook=Mock(), future_relay=object())
    target = obj._target_owner(None)
    draft = obj._draft_owner(None)
    assert target.name == draft.name == "plugin"
    assert target.tail is obj._verify_epilogue.capture_hook
    assert draft.tail is tail


def test_eager_round_orders_verify_commit_publication_and_hidden(monkeypatch):
    obj = _runtime()
    order = []
    bs, width = 2, 3
    candidates = torch.tensor([[10, 11, 12], [20, 21, 22]])
    lens = torch.tensor([5, 7])
    accept = NS(
        out_tokens=candidates,
        correct_len=torch.tensor([1, 0]),
        cap_trim_lens=torch.zeros(bs, dtype=torch.int32),
        commit_lens=torch.tensor([2, 1], dtype=torch.int32),
        new_seq_lens=torch.tensor([7, 8]),
        bonus=torch.tensor([99, 98]),
    )
    draft_input = runtime.DFlashDraftInputV2.create_idle_input(device="cpu")
    draft_input.nxt_kv_lens_cpu = None
    proposal = NS(
        draft_block_ids=candidates,
        draft_block=NS(draft_tokens=candidates[:, 1:], greedy_mask=None),
        folded=False,
        verify_ids=candidates,
        confidence=None,
        confidence_raw=None,
        acceptance_features=None,
    )
    logits = NS(
        next_token_logits=torch.zeros(bs * width, 100),
        hidden_states=torch.ones(bs * width, 4),
    )
    batch = _batch()
    batch.seq_lens, batch.seq_lens_cpu = lens, lens
    batch.spec_info = draft_input
    batch.req_pool_indices = torch.tensor([1, 2])
    batch.reqs, batch.forward_iter, batch.spec_verify_tier_num_tokens = [], 1, 0
    batch.sampling_info.vocab_size = 100
    verify = NS(
        facts=NS(all_greedy=True, edits_logits=False, truncates=False),
        needs_host_tree=False,
        build_row_inputs=lambda *a, **kw: order.append("row_inputs"),
        restrict_chain_accept_to_first_row=lambda *a, **kw: None,
        commit=lambda *a, **kw: order.append("sampling_commit"),
    )
    obj.device, obj.gamma, obj.verify_num_draft_tokens = "cpu", width - 1, width
    obj._block_pos_offsets = torch.arange(width)
    obj.target_worker = NS(
        model_runner=NS(
            model=object(), sampling_pipeline=NS(plan_verify=lambda *a, **kw: verify)
        )
    )
    obj.model_runner = NS(
        ngram_embedding_manager=NS(
            update_after_verify=lambda **kw: order.append("engram_commit")
        )
    )
    obj._proposer = NS(
        draft_block_ids_view=lambda **kw: candidates,
        propose=lambda **kw: order.append("draft") or proposal,
    )
    obj._observers = NS(
        begin_step=lambda: order.append("begin"),
        segment=lambda *a: nullcontext(),
        observe_verify_step=lambda **kw: order.append("observe"),
    )
    obj._draft_context = nullcontext
    obj._verify_planner = NS(
        mode_value="static",
        resolve_verify_token_budget=lambda **kw: None,
        schedule_layout=lambda **kw: None,
        should_run_compact=lambda **kw: False,
    )
    obj._verify_executor = NS(
        verify_epilogue=None,
        begin_simulated_step=lambda: order.append("simulate"),
        run_non_compact=lambda **kw: (
            order.append("target") or NS(logits_output=logits, can_run_cuda_graph=False)
        ),
        accept_and_finalize=lambda **kw: order.append("accept") or accept,
    )
    obj._commit_target_mamba_states_after_verify = lambda **kw: order.append(
        "mamba_commit"
    )
    obj._commit_hidden = lambda **kw: order.append("hidden_commit")
    obj._publish_acceptance = lambda new_seq_lens, **kw: kw["on_publish"](new_seq_lens)
    obj._verify_inputs_ready = obj._simulated_correct_len = obj._verify_epilogue = (
        obj._deferred_draft_kv
    ) = None
    obj._sim_draw_ahead = False
    obj.num_folded_verify_ids_steps = 0
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *a: None)
    monkeypatch.setattr(
        torch, "get_device_module", lambda *a: NS(current_stream=lambda: None)
    )
    monkeypatch.setattr(
        runtime,
        "alloc_verify_window",
        lambda **kw: NS(positions_2d=torch.zeros(bs, width)),
    )
    monkeypatch.setattr(
        runtime.SpeculativeSamplingMaskCapture, "from_logits", lambda *a, **kw: None
    )
    result = obj._round(
        batch, on_publish=lambda *a, **kw: order.append("publish"), grammar_barrier=None
    )
    assert order == [
        "begin",
        "draft",
        "simulate",
        "target",
        "row_inputs",
        "accept",
        "sampling_commit",
        "engram_commit",
        "publish",
        "mamba_commit",
        "hidden_commit",
        "observe",
    ]
    assert torch.equal(result.accept_lens, accept.commit_lens)
    assert torch.equal(
        result.block_accept_lens, accept.correct_len + 1 + accept.cap_trim_lens
    )
    assert logits.hidden_states is None


@pytest.mark.parametrize(
    "device, widths, reason, legacy",
    [
        ("cpu", (3, 6), "CUDA graphs are unavailable", False),
        (
            "cuda",
            (),
            "the target build covers none of the configured graph widths",
            False,
        ),
        (
            "cuda",
            (3, 6),
            "the host retains the stock DSpark deferred KV implementation",
            True,
        ),
    ],
)
@pytest.mark.parametrize("simulate", [False, True])
def test_binding_constructs_the_runtime_with_only_declared_worker_reads(
    monkeypatch, device, widths, reason, legacy, simulate
):
    _host_envs(monkeypatch, legacy=legacy)
    names = runtime.DSPARK_BINDINGS
    scalar = torch.zeros(1, dtype=torch.int64) if simulate else None
    rng = torch.Generator().manual_seed(7) if simulate else None
    target_runner = NS(model_config=NS(hf_text_config=NS(model_type="deepseek_v41")))
    target = NS(model_runner=target_runner, random_seed=7)
    worker = NS(
        device=device,
        gamma=2,
        verify_num_draft_tokens=3,
        _target_worker=target,
        model_runner=target_runner,
        draft_model_runner=NS(),
        draft_model=torch.nn.Linear(1, 1),
        _kv_injector=object(),
        _tp_sync=object(),
        _draft_context=nullcontext,
        _verify_planner=NS(mode_value="static"),
        _observers=object(),
        _observe_acceptance=lambda **kw: None,
        _commit_target_mamba_states_after_verify=lambda **kw: None,
        _verify_executor=NS(
            commit_hidden=lambda **kw: None, _simulated_acc_len_rng=rng
        ),
        _simulated_correct_len=scalar,
        _proposer=NS(propose=lambda **kw: None, draft_block_ids_view=lambda **kw: None),
        _draft_sampler=None,
    )
    monkeypatch.setattr(
        runtime, "get_parallel", lambda: NS(attn_dp_enabled=False, pp_size=1, tp_rank=0)
    )
    monkeypatch.setattr(
        runtime,
        "get_exec",
        lambda: NS(graph=NS(cuda_graph_config=NS(decode=NS(bs=[1, 2])))),
    )
    monkeypatch.setattr(
        runtime, "get_spec", lambda: NS(speculative_use_block_verification=False)
    )
    monkeypatch.setattr(runtime, "make_rejection_noise", lambda *a: None)
    monkeypatch.setattr(
        runtime, "build_block_pos_offsets", lambda **kw: torch.arange(3)
    )
    monkeypatch.setattr(
        runtime,
        "MetadataState",
        Mock(side_effect=AssertionError("unserved build claimed metadata")),
    )
    monkeypatch.setattr(host, "megakernel_agree", lambda *a, **kw: None)
    binding = host.DSparkBinding(worker, names)
    with runtime.envs.SGLANG_SIMULATE_ACC_LEN.override(2 if simulate else 0):
        obj = runtime.DSparkRuntime(binding, NS(widths=widths))
    assert not obj.admission.batch_sizes
    assert obj._build_refusal == reason
    assert obj._metadata is None
    assert not hasattr(worker, "_metadata")
    assert obj._simulated_correct_len is scalar
    assert obj._verify_executor._simulated_acc_len_rng is rng
    if legacy:
        assert obj._deferred_draft_kv is None
        assert obj._verify_epilogue is None
        assert obj.before_draft_forward is None
        stock_kv = torch.zeros(2, 3)
        hidden = torch.arange(6).reshape(2, 3)
        binding.graph_owners.set_stock_tail("target", stock_kv.copy_)
        monkeypatch.setattr(host, "get_parallel", lambda: NS(tp_rank=0))
        # The host dispatch declines before effects; its original graph tail remains usable.
        dispatch = host.DSparkDispatch(obj, binding)
        assert dispatch.decode_round(_batch()) is None
        owner = binding.graph_owners.select(host.GraphKey(1, "target", ("size", 2)))
        assert owner.name == "stock"
        owner.tail(hidden)
        assert torch.equal(stock_kv, hidden)
        assert binding.future_relay is None


@pytest.mark.parametrize("simulate_fold", [False, True])
def test_scheduler_allocates_pools_before_the_first_target_owner(
    monkeypatch, simulate_fold
):
    _host_envs(monkeypatch)
    from sglang.srt.layers.attention.dsv4 import unified_kv_gate

    from sgl_nvidia_mega.deepseek_v41.dspark import deferred_draft_kv

    class Runner(NS):
        def __getattribute__(self, name):
            if (
                name
                in {
                    "req_to_token_pool",
                    "token_to_kv_pool",
                    "attn_backend",
                    "decode_cuda_graph_runner",
                    "prefill_cuda_graph_runner",
                }
                and not self.ready
            ):
                raise AssertionError(f"runtime construction read {name} before init")
            return super().__getattribute__(name)

    def cpu_allocation(allocate):
        def call(*args, **kwargs):
            return allocate(*args, **(kwargs | {"device": "cpu"}))

        return call

    for name in ("arange", "zeros", "ones", "empty"):
        monkeypatch.setattr(torch, name, cpu_allocation(getattr(torch, name)))
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    parallel = NS(attn_dp_enabled=False, pp_size=1, tp_rank=0)
    monkeypatch.setattr(runtime, "get_parallel", lambda: parallel)
    monkeypatch.setattr(deferred_draft_kv, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        runtime,
        "get_exec",
        lambda: NS(
            graph=NS(cuda_graph_config=NS(decode=NS(bs=[1, 2]))),
            overlap=NS(enable_two_batch_overlap=False),
        ),
    )
    monkeypatch.setattr(
        runtime, "get_spec", lambda: NS(speculative_use_block_verification=False)
    )
    monkeypatch.setattr(runtime, "is_unified_kv_triton", lambda: False)
    monkeypatch.setattr(unified_kv_gate, "is_unified_kv_triton", lambda: False)
    monkeypatch.setattr(
        deferred_draft_kv,
        "get_memory",
        lambda: NS(
            enable_unified_memory=False,
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        ),
    )
    monkeypatch.setattr(
        deferred_draft_kv, "get_disagg", lambda: NS(disaggregation_mode="null")
    )
    monkeypatch.setattr(host, "megakernel_agree", Mock())
    draft_built = NS(can_join_before_kv_write=True)
    monkeypatch.setattr(runtime, "built_megakernel", lambda model: draft_built)
    text_config = NS(
        model_type="deepseek_v41",
        candidate_source_layer_id=0,
        candidate_topk_blocks=2,
        candidate_block_size=64,
        compress_ratios=[1, 2],
        index_topk=4,
    )
    runners = [
        Runner(
            ready=False,
            req_to_token_pool=None,
            token_to_kv_pool=None,
            attn_backend=None,
            decode_cuda_graph_runner=None,
            prefill_cuda_graph_runner=None,
            model_config=NS(
                hf_text_config=text_config,
                hf_config=NS(architectures=["DeepseekV4ForCausalLMDSpark"]),
            ),
            spec_algorithm=NS(is_dspark=lambda: True),
            is_draft_worker=is_draft,
            device="cuda",
            gpu_id=0,
            lora_manager=None,
        )
        for is_draft in (False, True)
    ]
    target_runner, draft_runner = runners
    worker = NS(
        device="cuda",
        gamma=2,
        verify_num_draft_tokens=3,
        _target_worker=NS(model_runner=target_runner, random_seed=7),
        model_runner=target_runner,
        draft_model_runner=draft_runner,
        draft_model=torch.nn.Linear(1, 1),
        _kv_injector=object(),
        _tp_sync=NS(enabled=lambda site: False),
        _draft_context=nullcontext,
        _verify_planner=NS(mode_value="static"),
        _observers=object(),
        _observe_acceptance=lambda **kw: None,
        _commit_target_mamba_states_after_verify=lambda **kw: None,
        _verify_executor=NS(
            commit_hidden=lambda **kw: None,
            _simulated_acc_len_rng=torch.Generator().manual_seed(7),
        ),
        _simulated_correct_len=torch.zeros(1, dtype=torch.int64),
        _proposer=NS(propose=lambda **kw: None, draft_block_ids_view=lambda **kw: None),
        _draft_sampler=None,
    )
    binding = host.DSparkBinding(worker, runtime.DSPARK_BINDINGS)
    lease = Mock(wraps=binding._lease_relay)
    monkeypatch.setattr(binding, "_lease_relay", lease)
    with (
        runtime.envs.SGLANG_SIMULATE_ACC_LEN.override(2),
        runtime.envs.SGLANG_DSPARK_SIMULATE_FOLD.override(simulate_fold),
    ):
        obj = runtime.DSparkRuntime(
            binding, NS(widths=(3, 6), supports_dspark_projection=True)
        )
    assert obj.admission.batch_sizes == frozenset({1, 2})
    assert obj._metadata.early is not None
    assert obj._deferred_draft_kv is not None
    assert obj._verify_epilogue.simulate_fold is simulate_fold
    assert obj._verify_epilogue.future_relay is None
    assert not obj._verify_epilogue._post_fold
    lease.assert_not_called()

    for runner in runners:
        runner.req_to_token_pool = NS(req_to_token=torch.empty((5, 16)))
        runner.token_to_kv_pool = object()
        runner.attn_backend = object()
        runner.ready = True
    lease.assert_not_called()
    key = host.GraphKey(1, "target", ("size", 1), "candidate_filtered")
    owner = obj.graph_owners.select(key)
    assert owner.tail == obj._verify_epilogue.capture_hook
    assert obj._verify_epilogue.future_relay is binding.future_relay
    assert binding.future_relay.new_seq_lens.shape == (5,)
    assert obj._verify_epilogue._post_fold
    lease.assert_called_once_with()
    obj.graph_owners.select(key)
    obj.graph_owners.select(
        host.GraphKey(1, "target", ("size", 2), "candidate_unfiltered")
    )
    obj.graph_owners.select(host.GraphKey(2, "draft", ("size", 1)))
    lease.assert_called_once_with()
