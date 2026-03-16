from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple, Type

import regex as re

_GPT2_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _bytes_to_unicode() -> Dict[int, str]:
    printable = list(range(ord("!"), ord("~") + 1)) + list(
        range(ord("¡"), ord("¬") + 1)
    ) + list(range(ord("®"), ord("ÿ") + 1))
    byte_list = printable[:]
    code_points = printable[:]
    extra_index = 0
    for byte_value in range(2**8):
        if byte_value not in byte_list:
            byte_list.append(byte_value)
            code_points.append(2**8 + extra_index)
            extra_index += 1
    return {byte: chr(code_point) for byte, code_point in zip(byte_list, code_points)}


_BYTES_TO_UNICODE = _bytes_to_unicode()
_UNICODE_TO_BYTES = {char: byte for byte, char in _BYTES_TO_UNICODE.items()}


def _decode_token_str(token: str) -> bytes:
    return bytes(_UNICODE_TO_BYTES[ch] for ch in token)


class Tokenizer:
    def __init__(
        self,
        vocab: Dict[int, bytes],
        merges: List[Tuple[bytes, bytes]],
        special_tokens: Optional[List[str]] = None,
    ) -> None:
        self.vocab: Dict[int, bytes] = vocab
        self.merges: List[Tuple[bytes, bytes]] = merges
        self.token_to_id: Dict[bytes, int] = {token: idx for idx, token in vocab.items()}
        self.merge_ranks: Dict[Tuple[bytes, bytes], int] = {
            merge: rank for rank, merge in enumerate(merges)
        }

        self.special_tokens = special_tokens or []
        self.special_token_ids = {}
        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")
            token_id = self.token_to_id.get(token_bytes)
            if token_id is None:
                raise ValueError(f"Special token '{token}' is not present in the vocab.")
            self.special_token_ids[token] = token_id

        self.token_pattern = re.compile(_GPT2_PATTERN)
        self.special_pattern = None
        if self.special_tokens:
            escaped = "|".join(
                re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)
            )
            self.special_pattern = re.compile(f"({escaped})")

    @classmethod
    def from_files(
        cls: Type["Tokenizer"],
        vocab_filepath: str | Path,
        merges_filepath: str | Path,
        special_tokens: Optional[List[str]] = None,
    ) -> "Tokenizer":
        vocab_path = Path(vocab_filepath)
        merges_path = Path(merges_filepath)
        vocab_json = json.loads(vocab_path.read_text(encoding="utf-8"))
        vocab = {int(idx): _decode_token_str(token) for token, idx in vocab_json.items()}

        merges: List[Tuple[bytes, bytes]] = []
        for line in merges_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            left, right = parts[:2]
            merges.append((_decode_token_str(left), _decode_token_str(right)))

        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> List[int]:
        if not text:
            return []

        segments = (
            self.special_pattern.split(text) if self.special_pattern else [text]
        )
        token_ids: List[int] = []
        for segment in segments:
            if not segment:
                continue
            special_id = self.special_token_ids.get(segment)
            if special_id is not None:
                token_ids.append(special_id)
            else:
                for match in self.token_pattern.finditer(segment):
                    token_ids.extend(self.encode_token(match.group(0)))
        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            for token_id in self.encode(text):
                yield token_id

    @lru_cache(maxsize=16 * 1024)
    def encode_token(self, word: str) -> List[int]:
        token_bytes = word.encode("utf-8")
        if not token_bytes:
            return []

        tokens = [bytes([b]) for b in token_bytes]
        if not tokens:
            return []

        while len(tokens) > 1:
            best_rank = float("inf")
            best_pair: Optional[Tuple[bytes, bytes]] = None
            for pair in self._get_pairs(tokens):
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            merged: List[bytes] = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == first and tokens[i + 1] == second:
                    merged.append(tokens[i] + tokens[i + 1])
                    i += 2
                else:
                    merged.append(tokens[i])
                    i += 1
            tokens = merged

        try:
            return [self.token_to_id[token] for token in tokens]
        except KeyError as exc:
            missing = exc.args[0]
            raise KeyError(f"Token {missing!r} missing from vocabulary.") from None

    def decode(self, ids: List[int]) -> str:
        if not ids:
            return ""
        byte_sequence = b"".join(self.vocab[i] for i in ids)
        return byte_sequence.decode("utf-8", errors="replace")

    @staticmethod
    def _get_pairs(tokens: List[bytes]) -> List[Tuple[bytes, bytes]]:
        return list(zip(tokens, tokens[1:]))
