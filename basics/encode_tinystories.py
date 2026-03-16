from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

from basics.pretokenization_example import find_chunk_boundaries
from basics.tokenizer import BPETokenizer

def _gpt2_bytes_to_unicode() -> dict[int, str]:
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

def _decode_token_str(token: str) -> bytes:
    return bytes(UNICODE_TO_BYTES[ch] for ch in token)

def load_vocab_merges(vocab_path: Path, merges_path: Path) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab_json = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab = {int(idx): _decode_token_str(token) for token, idx in vocab_json.items()}
    merges: list[tuple[bytes, bytes]] = []
    for line in merges_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        left, right = line.split()
        merges.append((_decode_token_str(left), _decode_token_str(right)))
    return vocab, merges

def encode_corpus(
    tokenizer: BPETokenizer,
    corpus_path: Path,
    output_path: Path,
    *,
    special_token: str | None = None,
    target_chunk_bytes: int = 16 * 1024 * 1024,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    file_size = corpus_path.stat().st_size
    if file_size == 0:
        output_path.write_bytes(b"")
        return 0

    if target_chunk_bytes <= 0:
        target_chunk_bytes = 16 * 1024 * 1024

    separator = (
        special_token
        if special_token
        else (tokenizer.special_tokens[0] if getattr(tokenizer, "special_tokens", None) else "\n")
    )
    if not separator:
        separator = "\n"
    separator_bytes = separator.encode("utf-8")

    approx_chunks = max(1, file_size // target_chunk_bytes)
    max_chunks = max(1, (os.cpu_count() or 1) * 4)
    desired_chunks = int(min(max_chunks, max(1, approx_chunks)))

    total_tokens = 0
    with corpus_path.open("rb") as src, output_path.open("wb") as dst:
        boundaries = find_chunk_boundaries(src, 8, separator_bytes)
        if len(boundaries) < 2:
            boundaries = [0, file_size]
        spans = [(start, end) for start, end in zip(boundaries[:-1], boundaries[1:]) if end > start]
        if not spans:
            spans = [(0, file_size)]

        progress = tqdm(total=file_size, desc=f"Encoding {corpus_path.name}", unit="B", unit_scale=True)

        for start, end in spans:
            src.seek(start)
            chunk_bytes = src.read(end - start)
            bytes_read = len(chunk_bytes)
            if bytes_read:
                progress.update(bytes_read)
            if not chunk_bytes:
                continue

            try:
                chunk_text = chunk_bytes.decode("utf-8")
            except UnicodeDecodeError:
                chunk_text = chunk_bytes.decode("utf-8", errors="ignore")

            if not chunk_text:
                continue

            ids_list = tokenizer.encode(chunk_text)
            if not ids_list:
                continue

            ids = np.asarray(ids_list, dtype=np.uint16)
            dst.write(ids.tobytes())
            total_tokens += ids.size

        progress.close()

    return total_tokens

def main() -> None:
    parser = argparse.ArgumentParser(description="Encode TinyStories corpora with a trained tokenizer.")
    base_dir = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--vocab",
        type=Path,
        default=base_dir / "data" / "tinystories_bpe" / "vocab.json",
        help="Path to the serialized vocabulary JSON.",
    )
    parser.add_argument(
        "--merges",
        type=Path,
        default=base_dir / "data" / "tinystories_bpe" / "merges.txt",
        help="Path to the serialized merges text file.",
    )
    parser.add_argument(
        "--special-token",
        type=str,
        default="<|endoftext|>",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=base_dir / "data" / "TinyStoriesV2-GPT4-train.txt",
        help="Training corpus to encode.",
    )
    parser.add_argument(
        "--valid",
        type=Path,
        default=base_dir / "data" / "TinyStoriesV2-GPT4-valid.txt",
        help="Validation corpus to encode (optional).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "data",
        help="Directory where encoded binaries will be written.",
    )

    args = parser.parse_args()

    vocab, merges = load_vocab_merges(args.vocab, args.merges)
    tokenizer = BPETokenizer.from_serialized(vocab=vocab, merges=merges, special_tokens=[args.special_token])

    train_out = args.output_dir / "tinystories_train.uint16.bin"
    train_tokens = encode_corpus(tokenizer, args.train, train_out, special_token=args.special_token)
    print(f"Train: {train_tokens:,} tokens written to {train_out} (≈ {train_tokens * 2 / 1e6:.2f} MB)")

    if args.valid.exists():
        valid_out = args.output_dir / "tinystories_valid.uint16.bin"
        valid_tokens = encode_corpus(tokenizer, args.valid, valid_out, special_token=args.special_token)
        print(f"Valid: {valid_tokens:,} tokens written to {valid_out} (≈ {valid_tokens * 2 / 1e6:.2f} MB)")
    else:
        print("Validation corpus not found; skipping.")

if __name__ == "__main__":
    main()
