# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared config builders for EC connector unit tests."""

import uuid
from unittest.mock import Mock

import torch

from sonar.config import ModelConfig, SonarConfig
from sonar.config.ec_events import ECEventsConfig
from sonar.config.ec_transfer import ECRole, ECTransferConfig
from sonar.config.parallel import ParallelConfig

# The scheduler derives its per-load ack count from the PCP size only under the
# `mp` backend -- which also keeps the world size off the local GPU count, so
# TP > 1 stays expressible on a single-GPU host.
_EXECUTOR_BACKEND = "mp"
_PCP_SIZE = 1


_EMBED_WIDTH = 32


def create_ec_sonar_config(
    *,
    ec_role: ECRole = "ec_both",
    tensor_parallel_size: int = 1,
    rank: int = 0,
    dtype: torch.dtype = torch.float16,
    encoder_output_widths: dict[str, int] | None = None,
    ec_events_config: ECEventsConfig | None = None,
) -> Mock:
    """Build a `SonarConfig` stand-in for EC connector unit tests.

    `ec_transfer_config` and `parallel_config` are the real config objects, so
    role derivation and the rank arithmetic the connector depends on behave as
    they do in production.

    `model_config` supplies a dtype and embedding width without resolving an
    HF model or inspecting its architecture.

    Args:
        ec_role: EC role this instance plays. `is_ec_producer` and
            `is_ec_consumer` are derived from it, as in production.
        tensor_parallel_size: TP degree.
        rank: Global rank of this worker.
        dtype: Encoder cache dtype.
        encoder_output_widths: Per-modality encoder output width, as a
            producer measures it at startup. Defaults to the embedding width.
        ec_events_config: EC events config. Defaults to events disabled.

    Returns:
        A `SonarConfig`-specced mock carrying the configs above.

    """
    parallel_config = ParallelConfig(
        tensor_parallel_size=tensor_parallel_size,
        prefill_context_parallel_size=_PCP_SIZE,
        distributed_executor_backend=_EXECUTOR_BACKEND,
        rank=rank,
    )
    ec_transfer_config = ECTransferConfig(
        # The role properties report False unless a connector is named.
        ec_connector="ECCPUConnector",
        ec_role=ec_role,
        engine_id=str(uuid.uuid4()),
    )
    ec_transfer_config.mm_encoder_output_widths = (
        dict.fromkeys(("image", "video", "audio"), _EMBED_WIDTH)
        if encoder_output_widths is None
        else encoder_output_widths
    )

    model_config = Mock(spec=ModelConfig)
    model_config.dtype = dtype
    model_config.get_inputs_embeds_size.return_value = _EMBED_WIDTH

    sonar_config = Mock(spec=SonarConfig)
    sonar_config.ec_transfer_config = ec_transfer_config
    sonar_config.parallel_config = parallel_config
    sonar_config.model_config = model_config
    sonar_config.ec_events_config = ec_events_config
    sonar_config.instance_id = f"ec-test-{uuid.uuid4()}"
    return sonar_config
