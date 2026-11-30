# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The host names the DSpark runtime consumes, checked against SGLang's exports."""

DSPARK_BINDINGS = frozenset({"graph_owners"})
DSPARK_GUARDS = {}
RUNTIME = "sgl_nvidia_mega.deepseek_v41.dspark.runtime:DSparkRuntime"
