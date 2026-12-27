"""
Pure-stdlib Python unit tests for MEDICO AI Foundry worker components.
Runs in environments without PyTorch/CUDA installed.
"""

import os
import sys
import tempfile
import unittest

WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKER_DIR not in sys.path:
    sys.path.insert(0, WORKER_DIR)

from medico_model import MedicoConfig, validate_config_dict
from medico_tokenizer import (
    DEFAULT_SPECIAL_TOKENS,
    MedicoTokenizer,
    encode_dataset_stream,
    load_tokenizer,
    parse_jsonl_rows,
    save_tokenizer,
    verify_tokenizer_model_compatibility,
)


def make_sample_tokenizer() -> MedicoTokenizer:
    chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.:/%,▁रोगीकोबुखारहै")
    vocab = list(DEFAULT_SPECIAL_TOKENS)
    for c in chars:
        if c not in vocab:
            vocab.append(c)
    # Add two deterministic merges
    merges = [
        {"a": "f", "b": "e", "merged": "fe", "frequency": 4},
        {"a": "fe", "b": "v", "merged": "fev", "frequency": 3},
    ]
    for m in merges:
        if m["merged"] not in vocab:
            vocab.append(m["merged"])
    tok_to_id = {tok: i for i, tok in enumerate(vocab)}
    return MedicoTokenizer(
        id="tok-py-test",
        name="Py Test BPE",
        special_tokens=list(DEFAULT_SPECIAL_TOKENS),
        vocab=vocab,
        token_to_id=tok_to_id,
        merges=merges,
        trained_on_chars=120,
    )


class TestMedicoTokenizer(unittest.TestCase):
    def test_encode_decode_roundtrip_and_merges(self):
        tok = make_sample_tokenizer()
        ids = tok.encode("fever रोगी को बुखार")
        self.assertTrue(len(ids) > 0)
        self.assertIn(tok.token_to_id["fev"], ids)
        self.assertEqual(tok.decode(ids), "fever रोगी को बुखार")

    def test_context_window_padding_and_truncation(self):
        tok = make_sample_tokenizer()
        padded = tok.encode_with_context_window("fever", max_length=12, pad=True, truncate=True)
        self.assertEqual(len(padded["inputIds"]), 12)
        self.assertEqual(len(padded["attentionMask"]), 12)
        self.assertFalse(padded["truncated"])
        self.assertEqual(padded["inputIds"][0], tok.bos_id)
        self.assertEqual(padded["inputIds"][-1], tok.pad_id)
        self.assertEqual(padded["attentionMask"][-1], 0)

        trunc = tok.encode_with_context_window("fever patient fever patient", max_length=8, pad=True, truncate=True)
        self.assertEqual(len(trunc["inputIds"]), 8)
        self.assertTrue(trunc["truncated"])
        self.assertEqual(trunc["inputIds"][-1], tok.eos_id)

    def test_save_load_roundtrip(self):
        tok = make_sample_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tokenizer.json")
            save_tokenizer(tok, path)
            reloaded = load_tokenizer(path)
            self.assertEqual(reloaded.vocab, tok.vocab)
            self.assertEqual(reloaded.encode("fever रोगी"), tok.encode("fever रोगी"))

    def test_parse_jsonl_and_stream_without_fabrication(self):
        tok = make_sample_tokenizer()
        empty_rows, invalid = parse_jsonl_rows("   \n  ")
        self.assertEqual(empty_rows, [])
        self.assertEqual(invalid, 0)
        empty_stream = encode_dataset_stream(empty_rows, tok, 64)
        self.assertEqual(empty_stream["tokens"], [])

        raw = '{"text":"fever 102"}\nnot-json\n{"instruction":"Check","output":"रोगी"}'
        rows, bad = parse_jsonl_rows(raw)
        self.assertEqual(len(rows), 2)
        self.assertEqual(bad, 1)
        stream = encode_dataset_stream(rows, tok, 64)
        self.assertEqual(stream["valid_rows"], 2)
        self.assertGreater(len(stream["tokens"]), 6)


class TestMedicoConfigValidation(unittest.TestCase):
    def test_valid_decoder_only_config(self):
        cfg = MedicoConfig(
            vocab_size=256,
            hidden_size=128,
            num_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=384,
            context_length=128,
            normalization="RMSNorm",
            positional_encoding="RoPE",
            activation="SwiGLU",
            attention_mechanism="causal_sdpa",
            dropout=0.05,
        )
        self.assertEqual(cfg.validate(), [])

    def test_rejects_incompatible_configs(self):
        bad_heads = MedicoConfig.from_dict({"hidden_size": 128, "num_attention_heads": 5, "num_key_value_heads": 1})
        self.assertTrue(any("divisible" in e for e in bad_heads.validate()))

        bad_rope = MedicoConfig.from_dict(
            {"hidden_size": 100, "num_attention_heads": 4, "num_key_value_heads": 4, "positional_encoding": "RoPE"}
        )
        self.assertTrue(any("RoPE" in e for e in bad_rope.validate()))

        bad_family = validate_config_dict({"family": "encoder_decoder", "vocab_size": 100, "hidden_size": 64, "num_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4, "intermediate_size": 128, "context_length": 64})
        self.assertTrue(any("encoder_decoder" in e for e in bad_family))

        bad_encoder_causal = validate_config_dict({"family": "encoder_only", "attention_mechanism": "causal_sdpa", "vocab_size": 100, "hidden_size": 64, "num_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4, "intermediate_size": 128, "context_length": 64})
        self.assertTrue(any("bidirectional" in e for e in bad_encoder_causal))

    def test_refuses_silent_vocab_expansion_and_parses_camelcase_and_attention_rules(self):
        with self.assertRaises(ValueError):
            MedicoConfig.from_dict(
                {"vocab_size": 100, "hidden_size": 64, "num_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4, "intermediate_size": 128, "context_length": 64},
                tokenizer_vocab_size=219,
            )

        nano = MedicoConfig.from_dict({
            "family": "decoder_only",
            "vocabSize": 32000,
            "hiddenSize": 512,
            "numLayers": 8,
            "numAttentionHeads": 8,
            "numKeyValueHeads": 4,
            "intermediateSize": 1408,
            "contextLength": 2048,
        })
        self.assertEqual(nano.num_layers, 8)
        self.assertEqual(nano.vocab_size, 32000)
        self.assertEqual(nano.attention_mechanism, "causal_sdpa")
        self.assertEqual(nano.validate(), [])

        enc = MedicoConfig.from_dict({
            "family": "encoder_only",
            "vocabSize": 256,
            "hiddenSize": 64,
            "numLayers": 2,
            "numAttentionHeads": 4,
            "numKeyValueHeads": 4,
            "intermediateSize": 128,
            "contextLength": 64,
        })
        self.assertEqual(enc.attention_mechanism, "bidirectional_sdpa")
        self.assertEqual(enc.validate(), [])

        dec_bidir = MedicoConfig.from_dict({
            "family": "decoder_only",
            "attention_mechanism": "bidirectional_sdpa",
            "vocabSize": 256,
            "hiddenSize": 64,
            "numLayers": 2,
            "numAttentionHeads": 4,
            "numKeyValueHeads": 4,
            "intermediateSize": 128,
            "contextLength": 64,
        })
        self.assertTrue(any("bidirectional_sdpa" in e for e in dec_bidir.validate()))

    def test_verify_tokenizer_model_compatibility_bounds(self):
        tok = make_sample_tokenizer()
        for sample in ["fever 102 F", "रोगी को बुखार है"]:
            ids = tok.encode(sample, add_bos=True, add_eos=True)
            self.assertTrue(all(0 <= tid < tok.vocab_size for tid in ids))

        exact = verify_tokenizer_model_compatibility(tok, tok.vocab_size, strict_exact=True)
        self.assertTrue(exact["compatible"])
        self.assertTrue(exact["exactVocabMatch"])

        padded = verify_tokenizer_model_compatibility(tok, 32000, strict_exact=False)
        self.assertTrue(padded["compatible"])
        self.assertFalse(padded["exactVocabMatch"])
        self.assertEqual(padded["unusedEmbeddingSlots"], 32000 - tok.vocab_size)

        padded_strict = verify_tokenizer_model_compatibility(tok, 32000, strict_exact=True)
        self.assertFalse(padded_strict["compatible"])

        too_small = verify_tokenizer_model_compatibility(tok, max(16, tok.vocab_size - 5), strict_exact=False)
        self.assertFalse(too_small["compatible"])
        self.assertTrue(any("Refusing to silently resize" in e for e in too_small["errors"]))


if __name__ == "__main__":
    unittest.main()

