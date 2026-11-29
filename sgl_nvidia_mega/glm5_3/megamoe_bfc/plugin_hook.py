# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MEGA_MOE_BFC: install the barrier-free count exchange into the inference MegaMoE kernel.

MEGA_MOE_BFC=1 sends counts and routes without waiting for any peer; MEGA_MOE_BFC=counts only
replaces the size exchange (routes still placed by the push CTAs). It supersedes SGLang's
tagged dispatch and per-CTA push layout options and keeps its single tail barrier option.
MEGA_MOE_BFC_POLL_NS sets the poll backoff (default 32); MEGA_MOE_BFC_DEBUG=1 bounds every
poll and traps with a printout; MEGA_MOE_BFC_PROXY_FENCE=0 (timing control only) drops the
async-proxy fence before each pull, as the stock and tagged dispatch pulls have none. Every EP rank
must use the same values.
"""
from __future__ import annotations

import importlib
import logging
import os

logger = logging.getLogger(__name__)
ENV = "MEGA_MOE_BFC"
MODES = {"1": "full", "counts": "counts"}
# SGLang installs its kernel options here, single tail barrier first; this wraps that tail.
TARGET = "sglang.srt.layers.moe.flashinfer_megamoe._install_sm107_dispatch_options"
# The option hook and the superseded switches exist only in SGLang trees that carry the
# FlashInfer inference MegaMoE options; register() is opt-in.
SGLANG_OPTIONAL_READS = {
    "srt/layers/moe/flashinfer_megamoe.py": (
        "_install_sm107_dispatch_options",
        "_sm107_dispatch_options_unsupported_reason",
    ),
    "srt/environ.py": (
        "envs",
        "SGLANG_OPT_FLASHINFER_MEGAMOE_SM107_TAGGED_DISPATCH",
        "SGLANG_OPT_FLASHINFER_MEGAMOE_SM107_PER_CTA_PUSH_LAYOUT",
    ),
}
SGLANG_READS = {"srt/plugins/hook_registry.py": ("HookRegistry", "HookType", "register", "AROUND")}
SUPERSEDED = (
    "SGLANG_OPT_FLASHINFER_MEGAMOE_SM107_TAGGED_DISPATCH",
    "SGLANG_OPT_FLASHINFER_MEGAMOE_SM107_PER_CTA_PUSH_LAYOUT",
)


def settings() -> tuple[str, int, bool, bool] | None:
    value = os.environ.get(ENV, "")
    if value in ("", "0"):
        return None
    if value not in MODES:
        raise ValueError(f"{ENV} must be 0, 1 or counts, got {value!r}")
    return (
        MODES[value],
        int(os.environ.get("MEGA_MOE_BFC_POLL_NS", "32")),
        os.environ.get("MEGA_MOE_BFC_DEBUG") == "1",
        os.environ.get("MEGA_MOE_BFC_PROXY_FENCE", "1") != "0",
    )


def hook(original, sm107_variant, top_k, *args, **kwargs):
    result = original(sm107_variant, top_k, *args, **kwargs)
    mode, poll_ns, debug, proxy_fence = settings()
    from sglang.srt.environ import envs

    flashinfer_megamoe = importlib.import_module("sglang.srt.layers.moe.flashinfer_megamoe")

    on = [name for name in SUPERSEDED if getattr(envs, name).get()]
    if on:
        raise RuntimeError(f"{ENV} replaces {', '.join(on)}; unset them")
    import flashinfer

    reason = flashinfer_megamoe._sm107_dispatch_options_unsupported_reason(sm107_variant, top_k, flashinfer.__version__)
    if reason is not None:
        raise RuntimeError(f"{ENV}={os.environ[ENV]} cannot run: {reason}")
    from sgl_nvidia_mega.glm5_3.megamoe_bfc import kernel

    kernel.install(mode, poll_ns, debug, proxy_fence)
    logger.info("%s engaged mode=%s poll_ns=%d debug=%s proxy_fence=%s", ENV, mode, poll_ns, debug, proxy_fence)
    return result


def register() -> bool:
    if settings() is None:
        return False
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, hook, HookType.AROUND)
    return True
