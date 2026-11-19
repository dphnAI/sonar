# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import pytest
import torch
from transformers import AutoTokenizer

from sonar.config import DeviceConfig, SonarConfig
from sonar.v1.structured_output.backend_guidance import GuidanceBackend
from sonar.v1.structured_output.backend_lm_format_enforcer import (
    LMFormatEnforcerBackend,
)
from sonar.v1.structured_output.backend_outlines import OutlinesBackend
from sonar.v1.structured_output.backend_types import (
    StructuredOutputBackend,
    StructuredOutputOptions,
)
from sonar.v1.structured_output.backend_xgrammar import XgrammarBackend
from sonar.v1.structured_output.utils import allocate_token_bitmask

TOKENIZER = "gpt2"
REGEX = "1a"
BACKENDS = (
    pytest.param("xgrammar", id="xgrammar"),
    pytest.param("guidance", id="guidance"),
    pytest.param("outlines", id="outlines"),
    pytest.param("lm-format-enforcer", id="lm-format-enforcer"),
)
BACKEND_CLASSES: dict[str, Callable[..., StructuredOutputBackend]] = {
    "xgrammar": XgrammarBackend,
    "guidance": GuidanceBackend,
    "outlines": OutlinesBackend,
    "lm-format-enforcer": LMFormatEnforcerBackend,
}


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER)


def _single_token(tokenizer, text: str) -> int:
    token_ids = tokenizer.encode(text)
    assert len(token_ids) == 1, (text, token_ids)
    return token_ids[0]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "vocab_size_delta",
    [32, -32],
    ids=["model-vocab-larger", "model-vocab-smaller"],
)
def test_vocab_size_is_respected(tokenizer, backend: str, vocab_size_delta: int):
    """Grammar mask must match the logits width (vocab size) required by sampling"""
    vocab_size = len(tokenizer) + vocab_size_delta

    if vocab_size_delta < 0:
        xfail_reason = {
            "guidance": ("llguidance requires the model vocabulary size to be at least the tokenizer vocabulary size"),
            "outlines": ("outlines requires a token mask at least as wide as the tokenizer vocabulary"),
        }.get(backend)
        if xfail_reason is not None:
            pytest.xfail(xfail_reason)

    structured_output_backend = BACKEND_CLASSES[backend](
        SonarConfig(device_config=DeviceConfig(device="cpu")),
        tokenizer,
        vocab_size,
    )

    assert structured_output_backend.vocab_size == vocab_size

    bitmask = allocate_token_bitmask(num_rows=1, vocab_size=vocab_size)
    assert bitmask.shape == (1, (vocab_size + 31) // 32)
    assert bitmask.dtype == torch.int32
    assert bitmask.device.type == "cpu"
    assert bitmask.is_contiguous()

    grammar = structured_output_backend.compile_grammar(StructuredOutputOptions.REGEX, REGEX)
    grammar.fill_bitmask(bitmask, 0)

    first = _single_token(tokenizer, "1")
    invalid = _single_token(tokenizer, "z")
    assert bitmask[0, first >> 5].item() & (1 << (first & 31))
    assert not bitmask[0, invalid >> 5].item() & (1 << (invalid & 31))


def test_allocate_token_bitmask_does_not_pin(monkeypatch):
    """EngineCore may be unable to create the CUDA context that pinning needs."""
    full = torch.full

    def full_pinning_fails(*args, pin_memory=False, **kwargs):
        if pin_memory:
            raise torch.AcceleratorError("CUDA error: out of memory")
        return full(*args, **kwargs)

    monkeypatch.setattr("sonar.utils.torch_utils.PIN_MEMORY", True)
    monkeypatch.setattr(torch, "full", full_pinning_fails)
    bitmask = allocate_token_bitmask(num_rows=1, vocab_size=32)
    assert not bitmask.is_pinned()


@pytest.mark.parametrize("backend", BACKENDS)
def test_accept_tokens_rejection_is_atomic(tokenizer, backend: str):
    structured_output_backend = BACKEND_CLASSES[backend](
        SonarConfig(device_config=DeviceConfig(device="cpu")),
        tokenizer,
        len(tokenizer),
    )
    grammar = structured_output_backend.compile_grammar(StructuredOutputOptions.REGEX, REGEX)

    first = _single_token(tokenizer, "1")
    invalid = _single_token(tokenizer, "z")

    assert not grammar.accept_tokens("request", [first, invalid])
    assert grammar.accept_tokens("request", [first])


@pytest.mark.parametrize("wrapper", ["group", "wrapper", "nested"])
def test_lmfe_wrapped_tokenizer_enforces_grammar(tokenizer, wrapper):
    class TokenizerWrapper:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

    class TokenizerGroup:
        def __init__(self, tokenizer):
            self._tokenizer = tokenizer

        def get_tokenizer(self):
            return self._tokenizer

    supplied = TokenizerWrapper(tokenizer) if wrapper in ("wrapper", "nested") else tokenizer
    if wrapper in ("group", "nested"):
        supplied = TokenizerGroup(supplied)

    backend = LMFormatEnforcerBackend(SonarConfig(device_config=DeviceConfig(device="cpu")), supplied, len(tokenizer))
    grammar = backend.compile_grammar(StructuredOutputOptions.REGEX, REGEX)
    first = _single_token(tokenizer, "1")
    invalid = _single_token(tokenizer, "z")
    last = _single_token(tokenizer, "a")
    assert not grammar.accept_tokens("request", [first, invalid])
    assert grammar.accept_tokens("request", [first, last])


def test_lmfe_padded_model_vocab_keeps_invalid_logits_masked(tokenizer):
    vocab_size = len(tokenizer) + 64
    backend = LMFormatEnforcerBackend(SonarConfig(device_config=DeviceConfig(device="cpu")), tokenizer, vocab_size)
    grammar = backend.compile_grammar(StructuredOutputOptions.CHOICE, '["0", "1"]')
    bitmask = backend.allocate_token_bitmask(1)
    grammar.fill_bitmask(bitmask, 0)

    def is_allowed(token_id):
        return bool(int(bitmask[0, token_id // 32]) & (1 << (token_id % 32)))

    assert is_allowed(_single_token(tokenizer, "0"))
    assert is_allowed(_single_token(tokenizer, "1"))
    assert not is_allowed(_single_token(tokenizer, "z"))
    assert not any(is_allowed(token_id) for token_id in range(len(tokenizer), vocab_size))
    assert grammar.accept_tokens("request", tokenizer.encode("1"))
    grammar.fill_bitmask(bitmask, 0)
    assert is_allowed(tokenizer.eos_token_id)
