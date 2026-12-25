# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from .utils import create_scheduler, create_sonar_config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_bidirectional_kv_xfer_rejects_host_buffer_at_init():
    sonar_config = create_sonar_config(kv_connector_extra_config={"bidirectional_kv_xfer": True})
    sonar_config.kv_transfer_config.kv_buffer_device = "cpu"
    with pytest.raises(ValueError, match="use_host_buffer=True"):
        create_scheduler(sonar_config)
