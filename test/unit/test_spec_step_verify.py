# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks of the speculative step's grammar and sharded verify fallbacks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt import runtime_context
from sglang.srt.layers import logits_processor
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.sampling import grammar_mask, sampling_pipeline
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import eagle_utils, spec_utils
from sglang.srt.speculative.sharded_verify import VocabShard

from sgl_nvidia_mega.spec_step import hooks, runner, switches
from sgl_nvidia_mega.spec_step.child_graph_capture import ChildGraphCapture


def test_grammar_hook_reaches_the_verify_stages(monkeypatch):
    """HookRegistry must update VerifyStep's imported alias too."""
    monkeypatch.setattr(switches, "enabled", lambda name: name == switches.STEP_GRAPH)
    target = "sglang.srt.sampling.grammar_mask.build_grammar_vocab_mask"
    (hook,) = [hook for name, kind, hook in hooks.hooks() if name == target]
    original = Mock()
    monkeypatch.setattr(grammar_mask, "build_grammar_vocab_mask", original)
    monkeypatch.setattr(sampling_pipeline, "build_grammar_vocab_mask", original)
    monkeypatch.setattr(HookRegistry, "_hooks", {target: []})
    HookRegistry.register(target, hook, HookType.AROUND)
    HookRegistry._apply_target(target, HookRegistry._hooks[target])

    batch = SimpleNamespace(reqs=[object()], sampling_info=object())
    verify = sampling_pipeline.VerifyStep(
        batch=batch,
        facts=SamplingFacts(grammar=True),
        watermark=None,
        watermark_full_mask=False,
    )
    tree, barrier, mask = object(), Mock(), object()
    build = Mock(return_value=mask)
    output = LogitsProcessorOutput(next_token_logits=torch.zeros(1, 1))
    with ChildGraphCapture(splice=False, overrides={"spec_grammar_vocab_mask": build}):
        verify.build_row_inputs(tree, logits_output=output, barrier=barrier)
    assert verify.grammar_mask is mask
    build.assert_called_once_with(
        original,
        reqs=batch.reqs,
        tree=tree,
        sampling_info=batch.sampling_info,
        device=output.next_token_logits.device,
        barrier=barrier,
    )
    original.assert_not_called()


def test_replay_grammar_mask_uses_the_live_batch_after_the_barrier():
    events = []

    class Grammar:
        def __init__(self):
            self.tokens = []

        def allocate_vocab_mask(self, *, vocab_size, batch_size, device):
            return torch.zeros(batch_size, 1, dtype=torch.int32, device=device)

        def fill_vocab_mask(self, mask, row):
            mask[row] = 1 << (2 if self.tokens else 1)

        def accept_token(self, token):
            self.tokens.append(token)

        def rollback(self, count):
            del self.tokens[-count:]

        def is_terminated(self):
            return False

    grammar = Grammar()
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(grammar=grammar)],
        sampling_info=SimpleNamespace(vocab_size=32, grammar_mask=object()),
    )
    # Avoid allocating a CUDA event; only replay's host work runs in this test.
    step = runner._GrammarStep.__new__(runner._GrammarStep)
    step.runner = SimpleNamespace(
        _live_batch=batch, _live_grammar_barrier=lambda: events.append("barrier")
    )
    step.tree_ready = SimpleNamespace(synchronize=lambda: events.append("tree_ready"))
    step.host_tree = (
        torch.tensor([[1, -1]]),
        torch.tensor([[-1, -1]]),
        torch.tensor([[0, 1]]),
    )
    step.mask = torch.empty(2, 1, dtype=torch.int32)
    assert step._build_mask() is step.mask
    assert events == ["barrier", "tree_ready"]
    assert step.mask.tolist() == [[2], [4]]
    assert grammar.tokens == []
    assert batch.sampling_info.grammar_mask is None


@pytest.mark.parametrize("bonus", [False, True])
def test_declined_shard_keys_gather_and_publish_full_logits(monkeypatch, bonus):
    """Both an initial refusal and a simulated bonus refusal must gather once."""
    full = torch.tensor([[0.0, 1.0, 5.0, 2.0], [1.0, 2.0, 0.0, 6.0]])
    gathered = torch.stack((full[:, :2], full[:, 2:])).half()
    gather = Mock(side_effect=lambda out, local: out.copy_(gathered.flatten()))
    parallel = SimpleNamespace(
        tp_group=SimpleNamespace(world_size=2, all_gather_into_tensor=gather)
    )
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    monkeypatch.setattr(logits_processor, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        eagle_utils,
        "get_spec",
        lambda: SimpleNamespace(speculative_use_rejection_sampling=False),
    )
    monkeypatch.setattr(eagle_utils, "_is_hip", False)
    monkeypatch.setattr(eagle_utils, "_chain_accept_applies", lambda **kwargs: False)
    monkeypatch.setattr(eagle_utils, "sampling_argmax", lambda x: x.argmax(dim=-1))
    tokens = full.argmax(dim=-1)
    keys = Mock(side_effect=[tokens, None] if bonus else [None])
    monkeypatch.setattr(eagle_utils, "_sharded_tokens", keys)

    def greedy(**kwargs):
        kwargs["predicts"].copy_(kwargs["target_predict"].flatten())
        kwargs["accept_index"].copy_(torch.tensor([[0, 1]]))
        kwargs["accept_token_num"].fill_(1)
        return kwargs["predicts"], kwargs["accept_index"], kwargs["accept_token_num"]

    monkeypatch.setattr(eagle_utils, "verify_tree_greedy_func", greedy)
    monkeypatch.setattr(spec_utils, "SIMULATE_ACC_LEN", 1 if bonus else -1)
    monkeypatch.setattr(spec_utils, "SIMULATE_ACC_TOKEN_MODE", "real-draft-token")
    simulate = Mock(side_effect=lambda **kwargs: kwargs["accept_index"])
    monkeypatch.setattr(spec_utils, "generate_simulated_accept_index_device", simulate)
    output = LogitsProcessorOutput(
        next_token_logits=full[:, :2].half(),
        next_token_logits_vocab_shard=VocabShard(start=0, valid=2, vocab_size=4),
    )
    verify_input = SimpleNamespace(
        draft_token_num=2,
        max_tree_depth=2,
        tree_topk=1,
        retrieve_index=None,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
    )
    rng = torch.random.get_rng_state()
    predict, accept_lens, accept_index = hooks._tree_accept()(
        verify_input=verify_input,
        batch=SimpleNamespace(device="cpu", seq_lens=torch.tensor([1])),
        logits_output=output,
        next_token_logits=output.next_token_logits,
        vocab_shard=output.next_token_logits_vocab_shard,
        sampling_info=SimpleNamespace(
            facts=SamplingFacts(all_greedy=True), sampling_seed=None
        ),
        candidates=torch.tensor([[0, 1]]),
        uno_target_max_top_k=None,
        watermark=False,
        simulated_acc_len=torch.tensor([1]) if bonus else None,
        simulated_acc_len_rng=None,
        sparse_bonus_argmax=bonus,
        local_keys=None,
    )
    gather.assert_called_once()
    assert keys.call_count == (2 if bonus else 1)
    assert output.next_token_logits_vocab_shard is None
    assert output.next_token_logits.dtype == torch.float32
    assert torch.equal(output.next_token_logits, full)
    assert torch.equal(predict, tokens)
    assert accept_lens.tolist() == [2]
    assert accept_index.tolist() == [[0, 1]]
    assert torch.equal(torch.random.get_rng_state(), rng)
    if bonus:
        assert torch.equal(
            simulate.call_args.kwargs["target_predict"], tokens.view(1, 2)
        )


@pytest.mark.parametrize("need_min_p", [False, True])
def test_sampled_verify_reads_min_p_from_sampling_facts(monkeypatch, need_min_p):
    monkeypatch.setattr(spec_utils, "SIMULATE_ACC_LEN", -1)
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(tp_group=SimpleNamespace(world_size=1)),
    )
    monkeypatch.setattr(eagle_utils, "_is_cpu", False)
    monkeypatch.setattr(eagle_utils, "_is_hip", False)
    monkeypatch.setattr(eagle_utils, "_is_xpu", False)
    monkeypatch.setattr(eagle_utils, "_chain_accept_applies", lambda **kwargs: False)
    monkeypatch.setattr(
        eagle_utils,
        "get_spec",
        lambda: SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        ),
    )
    monkeypatch.setattr(
        eagle_utils, "sampling_softmax", lambda logits, **kwargs: logits.softmax(dim=-1)
    )
    min_p = Mock(side_effect=lambda probs, thresholds: probs)
    monkeypatch.setattr(eagle_utils, "min_p_renorm_prob", min_p)
    monkeypatch.setattr(
        eagle_utils,
        "_verify_coins",
        lambda **kwargs: (torch.zeros(1, 2), torch.zeros(1)),
    )

    def sample(**kwargs):
        kwargs["predicts"].copy_(kwargs["target_probs"].argmax(dim=-1).flatten())
        kwargs["accept_index"].copy_(torch.tensor([[0, 1]]))
        kwargs["accept_token_num"].fill_(1)

    sampled = Mock(side_effect=sample)
    monkeypatch.setattr(eagle_utils, "tree_speculative_sampling_target_only", sampled)
    output = LogitsProcessorOutput(
        next_token_logits=torch.tensor([[0.0, 2.0], [3.0, 0.0]])
    )
    predict, accept_lens, _ = hooks._tree_accept()(
        verify_input=SimpleNamespace(
            draft_token_num=2,
            max_tree_depth=2,
            tree_topk=1,
            retrieve_index=None,
            retrieve_next_token=None,
            retrieve_next_sibling=None,
        ),
        batch=SimpleNamespace(device="cpu", seq_lens=torch.tensor([1])),
        logits_output=output,
        next_token_logits=output.next_token_logits,
        vocab_shard=None,
        sampling_info=SimpleNamespace(
            facts=SamplingFacts(need_min_p=need_min_p),
            temperatures=torch.tensor([1.0]),
            min_ps=torch.tensor([0.1]),
        ),
        candidates=torch.tensor([[0, 1]]),
        uno_target_max_top_k=None,
        watermark=False,
        simulated_acc_len=None,
        simulated_acc_len_rng=None,
        sparse_bonus_argmax=False,
        local_keys=None,
    )
    assert min_p.call_count == int(need_min_p)
    if need_min_p:
        assert torch.equal(min_p.call_args.args[1], torch.tensor([0.1, 0.1]))
    sampled.assert_called_once()
    assert predict.tolist() == [1, 0]
    assert accept_lens.tolist() == [2]
