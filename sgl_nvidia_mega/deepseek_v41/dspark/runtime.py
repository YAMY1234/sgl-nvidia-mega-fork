# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A DSpark runtime offer that leaves graph ownership and every round with stock."""

from typing import Any

from sgl_nvidia_mega.deepseek_v41.dspark.protocol import (
    DSPARK_BINDINGS,
    DSPARK_GUARDS,
)


class DSparkRuntime:
    bindings = DSPARK_BINDINGS
    guards = DSPARK_GUARDS

    def __init__(self, binding: Any, built: Any) -> None:
        self._binding = binding
        self._built = built
        self.graph_owners = binding.pull("graph_owners")

    def capture_draft_graphs(
        self, capture_stock, *, capture_decode_cuda_graph: bool
    ) -> None:
        capture_stock(capture_decode_cuda_graph=capture_decode_cuda_graph)

    def decode_round(
        self,
        batch,
        *,
        on_publish,
        grammar_barrier,
        coordination_plan=None,
    ) -> None:
        return None

    def finish_previous_round(self) -> None:
        pass

    def reset_cache(self) -> None:
        pass
