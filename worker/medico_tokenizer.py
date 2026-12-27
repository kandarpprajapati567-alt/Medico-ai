"""
MEDICO AI Foundry — Pure-Stdlib BPE Tokenizer (Exact Parity with src/lib/tokenizer.ts)
-------------------------------------------------------------------------------------
Loads/saves the exact `medico_bpe_v1` JSON contract produced by the Foundry frontend/backend.
Never falls back to raw UTF-8 byte tokenization.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_PRETOKENIZE_RE = re.compile(
    r"(\s+|[A-Za-z]+|[0-9]+|[\u0900-\u097F]+|[\u0A80-\u0AFF]+|[^\sA-Za-z0-9\u0900-\u097F\u0A80-\u0AFF]+)"
)
_WHITESPACE_RE = re.compile(r"^\s+$")

DEFAULT_SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", "<patient>", "<clinician>", "<source>"]


def pre_tokenize_words(text: str) -> List[str]:
    """Splits text preserving whitespace marker '▁' and keeping Devanagari/Gujarati runs intact."""
    matches = _PRETOKENIZE_RE.findall(text)
    if not matches:
        return []
    words: List[str] = []
    i = 0
    while i < len(matches):
        part = matches[i]
        if _WHITESPACE_RE.match(part):
            if i + 1 < len(matches):
                matches[i + 1] = "▁" + matches[i + 1]
            else:
                words.append("▁")
        else:
            words.append(part)
        i += 1
    return words


@dataclass
class MedicoTokenizer:
    id: str
    name: str
    special_tokens: List[str]
    vocab: List[str]
    token_to_id: Dict[str, int]
    merges: List[Dict[str, Any]]
    trained_on_chars: int = 0
    created_at: str = ""
    _merge_pairs: List[Tuple[str, str, str]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.vocab) < 4:
            raise ValueError(f"Tokenizer vocab too small ({len(self.vocab)} entries; minimum 4).")
        if not self.special_tokens:
            raise ValueError("Tokenizer special_tokens must not be empty.")
        for idx, tok in enumerate(self.vocab):
            mapped = self.token_to_id.get(tok)
            if mapped != idx:
                raise ValueError(
                    f"Tokenizer vocab/tokenToId mismatch at index {idx} for token {tok!r} (got {mapped!r})."
                )
        self._merge_pairs = [
            (str(m["a"]), str(m["b"]), str(m["merged"])) for m in self.merges
        ]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return self.token_to_id.get("<pad>", 0)

    @property
    def bos_id(self) -> int:
        return self.token_to_id.get("<bos>", 1)

    @property
    def eos_id(self) -> int:
        return self.token_to_id.get("<eos>", 2)

    @property
    def unk_id(self) -> int:
        return self.token_to_id.get("<unk>", 3)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MedicoTokenizer":
        if not isinstance(data, dict):
            raise ValueError("Tokenizer JSON must be an object.")
        vocab = data.get("vocab")
        special = data.get("specialTokens") or data.get("special_tokens")
        token_to_id = data.get("tokenToId") or data.get("token_to_id")
        merges = data.get("merges")
        if not isinstance(vocab, list) or not isinstance(special, list) or not isinstance(merges, list):
            raise ValueError("Invalid tokenizer: vocab, specialTokens, and merges must be lists.")
        if not isinstance(token_to_id, dict):
            raise ValueError("Invalid tokenizer: tokenToId must be a dict.")
        return cls(
            id=str(data.get("id", "tok-loaded")),
            name=str(data.get("name", "Loaded BPE Tokenizer")),
            special_tokens=[str(s) for s in special],
            vocab=[str(v) for v in vocab],
            token_to_id={str(k): int(v) for k, v in token_to_id.items()},
            merges=merges,
            trained_on_chars=int(data.get("trainedOnChars", data.get("trained_on_chars", 0))),
            created_at=str(data.get("createdAt", data.get("created_at", ""))),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": "medico_bpe_v1",
            "id": self.id,
            "name": self.name,
            "specialTokens": self.special_tokens,
            "vocab": self.vocab,
            "tokenToId": self.token_to_id,
            "merges": self.merges,
            "trainedOnChars": self.trained_on_chars,
            "createdAt": self.created_at,
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "MedicoTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        if not text:
            ids: List[int] = []
            if add_bos:
                ids.append(self.bos_id)
            if add_eos:
                ids.append(self.eos_id)
            return ids

        words = pre_tokenize_words(text)
        unk_id = self.unk_id
        ids = [self.bos_id] if add_bos else []

        for word in words:
            syms = list(word)
            for a, b, merged in self._merge_pairs:
                if len(syms) < 2:
                    break
                next_syms: List[str] = []
                i = 0
                changed = False
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                        next_syms.append(merged)
                        i += 2
                        changed = True
                    else:
                        next_syms.append(syms[i])
                        i += 1
                if changed:
                    syms = next_syms

            for sym in syms:
                ids.append(self.token_to_id.get(sym, unk_id))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_with_context_window(
        self,
        text: str,
        max_length: int,
        pad: bool = True,
        truncate: bool = True,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> Dict[str, Any]:
        if max_length < 4:
            raise ValueError(f"max_length must be >= 4, got {max_length}")

        ids = self.encode(text, add_bos=add_bos, add_eos=add_eos)
        original_length = len(ids)
        truncated = False

        if len(ids) > max_length and truncate:
            ids = ids[:max_length]
            if add_eos:
                ids[-1] = self.eos_id
            truncated = True

        attention_mask = [1] * len(ids)
        padded_count = 0
        if pad and len(ids) < max_length:
            padded_count = max_length - len(ids)
            ids.extend([self.pad_id] * padded_count)
            attention_mask.extend([0] * padded_count)

        return {
            "inputIds": ids,
            "attentionMask": attention_mask,
            "truncated": truncated,
            "paddedCount": padded_count,
            "originalLength": original_length,
        }

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        specials = set(self.special_tokens)
        parts: List[str] = []
        vocab_len = len(self.vocab)
        for tid in token_ids:
            if tid < 0 or tid >= vocab_len:
                continue
            tok = self.vocab[tid]
            if skip_special_tokens and tok in specials:
                continue
            parts.append(tok)
        text = "".join(parts).replace("▁", " ")
        if text.startswith(" "):
            text = text[1:]
        return text


def record_to_training_text(row: Dict[str, Any]) -> str:
    """Matches src/lib/dataPipeline.ts recordToTrainingText()."""
    if isinstance(row.get("text"), str) and row["text"].strip():
        return row["text"].strip()
    parts: List[str] = []
    if isinstance(row.get("instruction"), str) and row["instruction"].strip():
        parts.append(f"Instruction: {row['instruction'].strip()}")
    if isinstance(row.get("question"), str) and row["question"].strip():
        parts.append(f"Question: {row['question'].strip()}")
    if isinstance(row.get("input"), str) and row["input"].strip():
        parts.append(f"Input: {row['input'].strip()}")
    if isinstance(row.get("output"), str) and row["output"].strip():
        parts.append(f"Response: {row['output'].strip()}")
    if isinstance(row.get("answer"), str) and row["answer"].strip():
        parts.append(f"Answer: {row['answer'].strip()}")
    if isinstance(row.get("response"), str) and row["response"].strip():
        parts.append(f"Response: {row['response'].strip()}")
    if parts:
        return "\n".join(parts)
    fallback = [
        f"{k}: {v.strip()}"
        for k, v in row.items()
        if not str(k).startswith("_") and isinstance(v, str) and v.strip()
    ]
    return "\n".join(fallback)


def encode_dataset_stream(
    rows: List[Dict[str, Any]],
    tokenizer: MedicoTokenizer,
    context_length: int,
    add_bos: bool = True,
    add_eos: bool = True,
) -> Dict[str, Any]:
    """Encodes dataset records into a flat token stream with BOS/EOS separators (no padding waste)."""
    if not rows:
        return {"tokens": [], "valid_rows": 0, "skipped_rows": 0, "unknown_tokens": 0}
    tokens: List[int] = []
    valid_rows = 0
    skipped_rows = 0
    unknown_tokens = 0
    unk_id = tokenizer.unk_id
    for row in rows:
        if not isinstance(row, dict):
            skipped_rows += 1
            continue
        text = record_to_training_text(row)
        if not text:
            skipped_rows += 1
            continue
        ids = tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
        if len(ids) > context_length * 4:
            ids = ids[: context_length * 4]
        unknown_tokens += sum(1 for tid in ids if tid == unk_id)
        tokens.extend(ids)
        valid_rows += 1
    return {
        "tokens": tokens,
        "valid_rows": valid_rows,
        "skipped_rows": skipped_rows,
        "unknown_tokens": unknown_tokens,
    }


def load_tokenizer(path: str) -> MedicoTokenizer:
    return MedicoTokenizer.load(path)


def save_tokenizer(tokenizer: MedicoTokenizer, path: str) -> None:
    tokenizer.save(path)


def parse_jsonl_rows(raw_text: str) -> Tuple[List[Dict[str, Any]], int]:
    """Parses JSONL or JSON array text without fabricating fallback rows."""
    stripped = raw_text.strip()
    if not stripped:
        return [], 0
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            valid = [r for r in parsed if isinstance(r, dict)]
            return valid, len(parsed) - len(valid)
    rows: List[Dict[str, Any]] = []
    invalid = 0
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                invalid += 1
        except json.JSONDecodeError:
            invalid += 1
    return rows, invalid


def verify_tokenizer_model_compatibility(
    tokenizer: MedicoTokenizer,
    model_vocab_size: int,
    strict_exact: bool = False,
) -> Dict[str, Any]:
    """Verifies special tokens, contiguous vocab IDs, and embedding bounds against model_vocab_size."""
    errors: List[str] = []
    warnings: List[str] = []
    tok_size = tokenizer.vocab_size
    required_specials = ["<pad>", "<bos>", "<eos>", "<unk>"]
    special_ids: Dict[str, int] = {}

    if not isinstance(model_vocab_size, int) or model_vocab_size < 16:
        errors.append(f"Invalid model_vocab_size ({model_vocab_size}); must be an integer >= 16.")

    for idx, tok in enumerate(tokenizer.vocab):
        if tokenizer.token_to_id.get(tok) != idx:
            errors.append(f"Tokenizer vocab/tokenToId mismatch at index {idx} for {tok!r}.")
            break

    for sp in required_specials:
        tid = tokenizer.token_to_id.get(sp)
        if not isinstance(tid, int):
            errors.append(f"Required special token {sp} is missing from tokenizer.")
        else:
            special_ids[sp] = tid
            if tid < 0 or tid >= model_vocab_size:
                errors.append(f"Special token {sp} (id={tid}) is outside model embedding bounds [0, {model_vocab_size}).")
            if tid < 0 or tid >= tok_size:
                errors.append(f"Special token {sp} (id={tid}) is outside tokenizer vocab bounds [0, {tok_size}).")

    if tok_size > model_vocab_size:
        errors.append(
            f"Tokenizer vocab size ({tok_size}) exceeds model embedding size ({model_vocab_size}). "
            "Refusing to silently resize model embeddings."
        )

    exact_match = tok_size == model_vocab_size
    unused_slots = max(0, model_vocab_size - tok_size)

    if strict_exact and not exact_match:
        errors.append(
            f"Strict vocab equality required: tokenizer.vocab_size ({tok_size}) != model vocab_size ({model_vocab_size})."
        )
    elif not exact_match and tok_size < model_vocab_size:
        warnings.append(
            f"Padded embeddings: model vocab_size ({model_vocab_size}) > tokenizer.vocab_size ({tok_size}); "
            f"{unused_slots} embedding rows are unused."
        )

    return {
        "compatible": len(errors) == 0,
        "exactVocabMatch": exact_match,
        "tokenizerVocabSize": tok_size,
        "modelVocabSize": model_vocab_size,
        "unusedEmbeddingSlots": unused_slots,
        "specialTokenIds": special_ids,
        "errors": errors,
        "warnings": warnings,
    }

