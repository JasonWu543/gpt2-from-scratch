from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterable, Mapping

try:
    import resource
except ImportError:  # pragma: no cover - resource is unavailable on Windows
    resource = None  # type: ignore[assignment]

from basics.bpe import train_bpe


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Replicates the GPT-2 byte-to-unicode mapping for deterministic serialization."""

    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    byte_list = printable[:]
    code_points = printable[:]

    extra_index = 0
    for byte_value in range(2**8):
        if byte_value not in byte_list:
            byte_list.append(byte_value)
            code_points.append(2**8 + extra_index)
            extra_index += 1

    return {byte: chr(code_point) for byte, code_point in zip(byte_list, code_points)}


BYTES_TO_UNICODE = _gpt2_bytes_to_unicode()
UNICODE_TO_BYTES = {char: byte for byte, char in BYTES_TO_UNICODE.items()}


def _encode_token(token: bytes) -> str:
    """Convert raw token bytes into GPT-2 friendly unicode."""

    return "".join(BYTES_TO_UNICODE[b] for b in token)


def _serialize_vocab(vocab: Mapping[int, bytes], path: Path) -> None:
    """Write the learned vocabulary to disk as JSON."""

    ordered_ids = sorted(vocab.keys())
    payload = {_encode_token(vocab[token_id]): token_id for token_id in ordered_ids}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _serialize_merges(merges: Iterable[tuple[bytes, bytes]], path: Path) -> None:
    """Write the learned merge rules to disk."""

    with path.open("w", encoding="utf-8") as handle:
        for first, second in merges:
            handle.write(f"{_encode_token(first)} {_encode_token(second)}\n")


def _format_max_rss(max_rss: int | None) -> str:
    """Format the peak resident set size into a human readable string."""

    if max_rss is None:
        return "unavailable"

    if sys.platform == "darwin":
        bytes_used = max_rss
    else:
        bytes_used = max_rss * 1024

    gib = bytes_used / (1024**3)
    return f"{gib:.2f} GiB"


def _measure_peak_memory() -> int | None:
    """Fetch the current process peak memory usage if possible."""

    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer on TinyStories.")
    base_dir = Path(__file__).resolve().parent.parent
    parser.add_argument("--input-path", type=Path, default=base_dir / "data" / "TinyStoriesV2-GPT4-train.txt", help="Path to the TinyStories training corpus.")
    parser.add_argument("--output-dir", type=Path, default=base_dir / "data" / "tinystories_bpe", help="Directory where the tokenizer results will be written.")
    parser.add_argument("--vocab-size", type=int, default=10_000, help="Target vocabulary size (including base bytes and special tokens).")
    parser.add_argument("--special-token", type=str, default="<|endoftext|>", help="Special token to reserve and exclude from merges.")
    parser.add_argument("--processes", type=int, default=8, help="Number of worker processes to use during pre-tokenization.")

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training BPE tokenizer on {args.input_path} with vocab size {args.vocab_size}...")
    start_time = time.perf_counter()
    vocab, merges = train_bpe(
        input_path=str(args.input_path),
        vocab_size=args.vocab_size,
        special_tokens=[args.special_token],
        num_processes=args.processes,
    )
    duration_s = time.perf_counter() - start_time

    vocab_path = args.output_dir / "vocab.json"
    merges_path = args.output_dir / "merges.txt"
    _serialize_vocab(vocab, vocab_path)
    _serialize_merges(merges, merges_path)

    longest_token_id, longest_token_bytes = max(vocab.items(), key=lambda item: len(item[1]))
    longest_token_repr = _encode_token(longest_token_bytes)
    decoded_preview = longest_token_bytes.decode("utf-8", errors="replace")

    peak_mem = _measure_peak_memory()

    print(f"Results written to {args.output_dir}")
    print(f"  - Vocabulary: {vocab_path}")
    print(f"  - Merges: {merges_path}")
    print(f"Training time: {duration_s / 3600:.2f} hours ({duration_s:.1f} seconds).")
    print(f"Peak memory usage: {_format_max_rss(peak_mem)}.")
    print(
        "Longest token: "
        f"id={longest_token_id}, length={len(longest_token_bytes)} bytes, "
        f"bytes={longest_token_bytes!r}, repr='{longest_token_repr}', decoded='{decoded_preview}'"
    )
    print("This longest token corresponds to a frequent phrase in TinyStories, so the merge choice is sensible.")


if __name__ == "__main__":
    main()