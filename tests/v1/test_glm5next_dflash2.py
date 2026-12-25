# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 DFlash2 auxiliary hidden states and hybrid prefix reuse."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sonar.model_executor.models.interfaces import supports_eagle3
from sonar.models.glm5next.common import model as glm
from sonar.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from sonar.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from sonar.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec, MLAAttentionSpec
from sonar.v1.worker.gpu.spec_decode.eagle.eagle3_utils import set_eagle3_aux_hidden_state_layers
from tests.v1.core.utils import mamba_layer, new_kv_cache_group


class GlmAuxCaptureTest(unittest.TestCase):
    def make_model(self, layers):
        model = object.__new__(glm.Glm5NextModel)
        torch.nn.Module.__init__(model)
        model.start_layer = 0
        model.end_layer = len(layers)
        model._active_layers = layers
        model.layers = layers
        model.is_sequence_parallel = False
        model.norm = lambda x: x * 2
        return model

    def forward(self, model):
        with patch.object(
            glm,
            "get_pp_group",
            return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        ):
            return model.forward(None, torch.tensor([0]), None, torch.tensor([[1.0, 2.0]]))

    def test_plain_layer_capture_does_not_add_residual_twice(self):
        layer = Mock(
            return_value=(
                torch.tensor([[3.0, 4.0]]),
                torch.tensor([[10.0, 20.0]]),
                None,
                None,
            )
        )
        model = self.make_model([layer])
        baseline = self.forward(model)
        model._set_aux_hidden_state_layers((0, 1))
        output, aux = self.forward(model)
        torch.testing.assert_close(output, baseline, rtol=0, atol=0)
        torch.testing.assert_close(aux[0], torch.tensor([[1.0, 2.0]]))
        torch.testing.assert_close(aux[1], torch.tensor([[3.0, 4.0]]))

    def test_mhc_capture_materializes_streams_without_changing_target_state(self):
        hidden = torch.tensor([[3.0, 4.0]])
        residual = torch.tensor([[[5.0, 6.0], [7.0, 8.0]]])
        post = torch.tensor([[0.5, 1.5]])
        comb = torch.eye(2).unsqueeze(0)
        originals = [x.clone() for x in (hidden, residual, post, comb)]
        first = Mock(return_value=(hidden, residual, post, comb))

        def finish(positions, h, r, p, c):
            for got, expected in zip((h, r, p, c), (hidden, residual, post, comb)):
                self.assertIs(got, expected)
            return h + r.mean(1), None, None, None

        model = self.make_model([first, Mock(side_effect=finish)])
        model.config = SimpleNamespace(hc_mult=2)
        model._aux_post_op = Mock(
            side_effect=lambda h, r, p, c: h[:, None] * p[:, :, None] + torch.einsum("bij,bih->bjh", c, r)
        )
        baseline = self.forward(model)
        model._aux_post_op.assert_not_called()
        model._set_aux_hidden_state_layers((1, 2))
        output, aux = self.forward(model)
        torch.testing.assert_close(output, baseline, rtol=0, atol=0)
        torch.testing.assert_close(aux[0], torch.tensor([[9.0, 11.0]]))
        torch.testing.assert_close(aux[1], baseline / 2)
        for got, original in zip((hidden, residual, post, comb), originals):
            torch.testing.assert_close(got, original, rtol=0, atol=0)

    def test_multimodal_wrapper_configures_checkpoint_layers(self):
        self.assertTrue(supports_eagle3(glm.Glm5NextForConditionalGeneration))
        self.assertTrue(supports_eagle3(glm.Glm5NextForCausalLM))
        target = object.__new__(glm.Glm5NextForConditionalGeneration)
        torch.nn.Module.__init__(target)
        model = self.make_model([None] * 45)
        target.language_model = SimpleNamespace(
            embed_input_ids=lambda _: None,
            forward=lambda input_ids, positions: None,
            model=model,
        )
        target._language_model_names = ["language_model"]
        config = SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(dflash_config={"target_layer_ids": [5, 14, 24, 33, 42]})
            )
        )
        set_eagle3_aux_hidden_state_layers(target, config)
        self.assertEqual(model.aux_hidden_state_layers, (6, 15, 25, 34, 43))

    def test_sequence_parallel_capture_gathers_and_removes_padding(self):
        model = self.make_model([Mock(side_effect=lambda p, h, r, post, comb: (h + 1, None, None, None))])
        model.is_sequence_parallel = True
        model._set_aux_hidden_state_layers((0, 1))
        with (
            patch.object(glm, "sp_shard", side_effect=lambda h: h),
            patch.object(glm, "sp_all_gather", side_effect=lambda h: torch.cat([h, torch.zeros_like(h)])),
        ):
            output, aux = self.forward(model)
        torch.testing.assert_close(aux[0], torch.tensor([[1.0, 2.0]]))
        torch.testing.assert_close(aux[1], torch.tensor([[2.0, 3.0]]))
        torch.testing.assert_close(output, torch.tensor([[4.0, 6.0]]))

    def test_dflash_window_preserves_last_recurrent_checkpoint(self):
        block_size = 2304
        mla = MLAAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=576, dtype=torch.uint8)
        kda = mamba_layer(
            MambaSpec(block_size=block_size, shapes=((2, 2),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
            num_speculative_blocks=0,
        )
        draft = DFlashSlidingWindowManager.layer_config(
            AttentionSpec(block_size=block_size, num_kv_heads=2, head_size=128, dtype=torch.uint8),
            sliding_window=2048,
            num_speculative_tokens=7,
        )
        groups = [
            new_kv_cache_group(["mla"], mla),
            new_kv_cache_group(["kda"], kda),
            new_kv_cache_group(["draft"], draft),
        ]
        coordinator = HybridKVCacheCoordinator(
            KVCacheConfig(32, [], groups),
            max_model_len=16384,
            max_in_flight_tokens=16384,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
        )
        hashes = [bytes([i]) * 32 for i in range(4)]
        pool = coordinator.block_pool
        # The only recurrent checkpoint ends at token 9216. DFlash needs
        # only the last draft block to continue the 10240-token request.
        for gid, indices in [(0, range(4)), (1, [3]), (2, [3])]:
            blocks = [pool.null_block] * 4
            for i in indices:
                blocks[i] = pool.get_new_blocks(1)[0]
            pool.cache_full_blocks(
                SimpleNamespace(block_hashes=hashes), blocks, 0, 4, block_size, gid, materialized=True
            )
        _, hit, _ = coordinator.find_longest_cache_hit(hashes, 10239)
        self.assertEqual(hit, 9216)


if __name__ == "__main__":
    unittest.main(verbosity=2)
