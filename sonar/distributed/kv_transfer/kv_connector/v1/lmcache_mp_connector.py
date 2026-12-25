# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

from sonar.distributed.kv_transfer.kv_connector.v1.provider_imports import import_provider

if TYPE_CHECKING:
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
else:
    # Keep the connector and its wire protocol from the same LMCache installation.
    LMCacheMPConnector = import_provider("lmcache.integration.vllm.lmcache_mp_connector").LMCacheMPConnector
