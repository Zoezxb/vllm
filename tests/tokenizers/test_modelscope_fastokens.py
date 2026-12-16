# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE

from vllm.tokenizers import hf


@pytest.mark.parametrize(
    "ms,ft,wrapped,qwen,expected",
    [
        (True, True, False, True, True),
        (True, True, True, True, False),
        (True, True, False, False, False),
        (True, False, False, True, False),
        (False, True, False, True, False),
        (False, False, False, True, False),
    ],
)
def test_modelscope_backend_before_cache(
    monkeypatch, ms, ft, wrapped, qwen, expected
):
    class LoadedTokenizer:
        pass

    if qwen:
        LoadedTokenizer.__module__ = (
            "transformers.models.qwen3_5.tokenization_qwen3_5"
        )
    tok = LoadedTokenizer()
    original = object() if wrapped else Tokenizer(BPE())
    tok._tokenizer = original
    shim = object()

    def swap(tokenizer, shim_cls):
        assert tokenizer is tok
        assert shim_cls is shim
        tokenizer._tokenizer = shim

    spy = Mock(side_effect=swap)
    monkeypatch.setitem(
        sys.modules,
        "fastokens",
        SimpleNamespace(_swap_backend=spy, _ConfiguredTokenizerShim=shim),
    )
    monkeypatch.setattr(hf.envs, "VLLM_USE_MODELSCOPE", ms)
    monkeypatch.setattr(hf.envs, "VLLM_USE_FASTOKENS", ft)
    monkeypatch.setattr(hf.AutoTokenizer, "from_pretrained", Mock(return_value=tok))
    monkeypatch.setattr(
        hf, "get_sentence_transformer_tokenizer_config", Mock(return_value=None)
    )
    monkeypatch.setattr(hf, "get_cached_tokenizer", lambda t: t._tokenizer)

    for _ in range(2):
        result = hf.CachedHfTokenizer.from_pretrained("local")
        assert result is (shim if expected else original)
    assert spy.call_count == int(expected)
