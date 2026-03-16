from __future__ import annotations

import heapq
import os
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from multiprocessing import Pool, cpu_count

import regex as re
from tqdm import tqdm

from basics.pretokenization_example import find_chunk_boundaries

PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_COMPILED = re.compile(PATTERN)


class Node:
    __slots__ = ("value", "word_freq", "prev", "next")

    def __init__(self, value: int, word_freq: dict[str, int]) -> None:
        self.value = value
        self.word_freq = word_freq
        self.prev: Node | None = None
        self.next: Node | None = None


class _PQItem:
    __slots__ = ("freq", "id_pair", "byte_pair")

    def __init__(
        self,
        freq: int,
        id_pair: tuple[int, int],
        byte_pair: tuple[bytes, bytes],
    ) -> None:
        self.freq = freq
        self.id_pair = id_pair
        self.byte_pair = byte_pair

    def __lt__(self, other: _PQItem) -> bool:
        if self.freq != other.freq:
            return self.freq > other.freq
        return self.byte_pair > other.byte_pair


def _push_pair(
    pq: list[_PQItem],
    pair_freqs: dict[tuple[int, int], int],
    pair: tuple[int, int],
    vocab: dict[int, bytes],
) -> None:
    freq = pair_freqs.get(pair)
    if not freq or freq <= 0:
        return
    left_id, right_id = pair
    if left_id not in vocab or right_id not in vocab:
        return
    heapq.heappush(pq, _PQItem(freq, pair, (vocab[left_id], vocab[right_id])))


def pre_tokenize_and_count(
    args: tuple[bytes, dict[str, int], re.Pattern | None]
) -> Counter[tuple[int, ...]]:
    chunk_bytes, special_token_to_id, delimiter_pattern = args
    chunk = chunk_bytes.decode("utf-8", errors="ignore")
    special_tokens_set = set(special_token_to_id.keys())

    counter: Counter[tuple[int, ...]] = Counter()
    pieces = delimiter_pattern.split(chunk) if delimiter_pattern else [chunk]

    for piece in pieces:
        if not piece:
            continue
        if piece in special_tokens_set:
            counter.update([(special_token_to_id[piece],)])
            continue
        for match in PAT_COMPILED.finditer(piece):
            token_str = match.group(0)
            if token_str:
                counter.update([tuple(token_str.encode("utf-8"))])

    return counter


def _build_initial_vocab(special_tokens: Iterable[str]) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    existing = set(vocab.values())
    for token in special_tokens:
        token_bytes = token.encode("utf-8")
        if token_bytes in existing:
            continue
        vocab[len(vocab)] = token_bytes
        existing.add(token_bytes)
    return vocab


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_chunks: int = 8,
    num_processes: int | None = None,
    **_: object,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    special_tokens = special_tokens or []
    start_prepare = time.time()
    vocab = _build_initial_vocab(special_tokens)
    byte_to_token_id = {v: k for k, v in vocab.items()}
    special_token_to_id = {
        token: byte_to_token_id[token.encode("utf-8")] for token in special_tokens
    }

    delimiter_pattern: re.Pattern | None = None
    if special_tokens:
        escaped_tokens = [re.escape(t) for t in sorted(special_tokens, key=len, reverse=True)]
        if escaped_tokens:
            delimiter_pattern = re.compile(f"({'|'.join(escaped_tokens)})")

    with open(input_path, "rb") as f:
        separator = (special_tokens[0] if special_tokens else "<|endoftext|>").encode("utf-8")
        boundaries = find_chunk_boundaries(f, max(1, num_chunks), separator)

        chunk_args: list[tuple[bytes, dict[str, int], re.Pattern | None]] = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if end <= start:
                continue
            f.seek(start)
            chunk_bytes = f.read(end - start)
            if not chunk_bytes:
                continue
            chunk_args.append((chunk_bytes, special_token_to_id, delimiter_pattern))

    if not chunk_args:
        return vocab, []

    processes_to_use = num_processes if num_processes is not None else min(cpu_count(), 8)
    processes_to_use = max(1, min(processes_to_use, len(chunk_args)))

    prep_elapsed = time.time() - start_prepare
    print(f"Time taken before pretokenization: {prep_elapsed:.2f} seconds")

    all_word_freqs: Counter[tuple[int, ...]] = Counter()
    start_pretokenization = time.time()
    print(f"Starting pre-tokenization with {processes_to_use} processes on {len(chunk_args)} chunks...")

    chunksize = max(1, len(chunk_args) // (processes_to_use * 4))

    with Pool(processes=processes_to_use) as pool:
        iterator = pool.imap_unordered(pre_tokenize_and_count, chunk_args, chunksize=chunksize)
        for chunk_counter in tqdm(iterator, total=len(chunk_args), desc="Processing chunks"):
            all_word_freqs.update(chunk_counter)

    print(
        f"Pre-tokenization and initial counting time: {time.time() - start_pretokenization:.2f} seconds"
    )

    target_vocab_size = max(vocab_size, len(vocab))
    num_merges = target_vocab_size - len(vocab)
    if num_merges <= 0 or not all_word_freqs:
        return vocab, []

    merges: list[tuple[bytes, bytes]] = []
    pair_to_nodes: defaultdict[tuple[int, int], set[Node]] = defaultdict(set)

    for word_tuple, count in all_word_freqs.items():
        if len(word_tuple) < 2:
            continue
        word_freq = {"count": count}
        prev_node = Node(word_tuple[0], word_freq)
        for value in word_tuple[1:]:
            current_node = Node(value, word_freq)
            prev_node.next = current_node
            current_node.prev = prev_node
            pair_to_nodes[(prev_node.value, current_node.value)].add(prev_node)
            prev_node = current_node

    if not pair_to_nodes:
        return vocab, []

    pair_freqs: dict[tuple[int, int], int] = {
        pair: sum(node.word_freq["count"] for node in nodes) for pair, nodes in pair_to_nodes.items()
    }

    pq: list[_PQItem] = []
    for pair in pair_freqs:
        _push_pair(pq, pair_freqs, pair, vocab)

    pbar = tqdm(total=num_merges, desc="Performing BPE merges")
    start_merge = time.time()

    for _ in range(num_merges):
        if not pq:
            break

        best_pair: tuple[int, int] | None = None
        while pq:
            item = heapq.heappop(pq)
            current_freq = pair_freqs.get(item.id_pair)
            if current_freq is None or current_freq <= 0 or current_freq != item.freq:
                continue
            best_pair = item.id_pair
            break

        if best_pair is None:
            break

        left_id, right_id = best_pair
        new_token_id = len(vocab)
        merged_token_bytes = vocab[left_id] + vocab[right_id]
        merges.append((vocab[left_id], vocab[right_id]))
        vocab[new_token_id] = merged_token_bytes

        nodes = list(pair_to_nodes.get(best_pair, ()))
        for node1 in nodes:
            node2 = node1.next
            if (
                node2 is None
                or node1.value != left_id
                or node2.value != right_id
                or (node1.prev and node1.prev.next is not node1)
                or node2.prev is not node1
            ):
                continue

            word_freq = node1.word_freq["count"]

            if node1.prev:
                left_node = node1.prev
                old_left_pair = (left_node.value, node1.value)
                if old_left_pair in pair_freqs:
                    pair_freqs[old_left_pair] -= word_freq
                    pair_to_nodes[old_left_pair].discard(left_node)
                    if pair_freqs[old_left_pair] <= 0 or not pair_to_nodes[old_left_pair]:
                        pair_freqs.pop(old_left_pair, None)
                        pair_to_nodes.pop(old_left_pair, None)
                    else:
                        _push_pair(pq, pair_freqs, old_left_pair, vocab)

                new_left_pair = (left_node.value, new_token_id)
                pair_to_nodes[new_left_pair].add(left_node)
                pair_freqs[new_left_pair] = pair_freqs.get(new_left_pair, 0) + word_freq
                _push_pair(pq, pair_freqs, new_left_pair, vocab)

            if node2.next:
                right_node = node2.next
                old_right_pair = (node2.value, right_node.value)
                if old_right_pair in pair_freqs:
                    pair_freqs[old_right_pair] -= word_freq
                    pair_to_nodes[old_right_pair].discard(node2)
                    if pair_freqs[old_right_pair] <= 0 or not pair_to_nodes[old_right_pair]:
                        pair_freqs.pop(old_right_pair, None)
                        pair_to_nodes.pop(old_right_pair, None)
                    else:
                        _push_pair(pq, pair_freqs, old_right_pair, vocab)

                new_right_pair = (new_token_id, right_node.value)
                pair_to_nodes[new_right_pair].add(node1)
                pair_freqs[new_right_pair] = pair_freqs.get(new_right_pair, 0) + word_freq
                _push_pair(pq, pair_freqs, new_right_pair, vocab)

            node1.value = new_token_id
            node1.next = node2.next
            if node1.next:
                node1.next.prev = node1

        pair_freqs.pop(best_pair, None)
        pair_to_nodes.pop(best_pair, None)
        pbar.update(1)

    print(f"Merge time: {time.time() - start_merge:.2f} seconds")
    pbar.close()

    return vocab, merges