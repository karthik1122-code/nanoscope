"""Turn TinyStories parquet shards into token streams on disk.

The training loop reads a flat uint16 array with numpy's memmap, so the data
never has to fit in memory and a batch is a few random slices.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VOCAB_SIZE = 8192
END_OF_TEXT = "<|endoftext|>"


def iter_stories(parquet_paths: list[Path], limit: int | None = None):
    import pyarrow.parquet as pq

    seen = 0
    for path in parquet_paths:
        table = pq.read_table(path, columns=["text"])
        for chunk in table.column("text").chunks:
            for text in chunk.to_pylist():
                if not text:
                    continue
                yield text.strip()
                seen += 1
                if limit is not None and seen >= limit:
                    return


def train_tokenizer(
    parquet_paths: list[Path],
    out_path: Path,
    vocab_size: int = VOCAB_SIZE,
    sample: int = 200_000,
):
    """Train a byte-level BPE.

    Byte level means there is no unknown token: anything can be encoded, at
    worst one byte at a time. 8k merges is plenty for TinyStories, whose
    vocabulary is deliberately small.
    """
    from tokenizers import ByteLevelBPETokenizer

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train_from_iterator(
        iter_stories(parquet_paths, limit=sample),
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[END_OF_TEXT],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def encode_corpus(
    parquet_paths: list[Path],
    tokenizer,
    out_dir: Path,
    val_fraction: float = 0.005,
    limit: int | None = None,
    batch: int = 2000,
) -> dict:
    """Encode every story, separated by the end-of-text token, into bin files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eot = tokenizer.token_to_id(END_OF_TEXT)
    if eot is None:
        raise ValueError("tokenizer is missing the end-of-text token")

    buffer: list[str] = []
    tokens: list[np.ndarray] = []
    total = 0

    def flush() -> None:
        nonlocal total
        if not buffer:
            return
        for encoding in tokenizer.encode_batch(buffer):
            ids = np.array(encoding.ids + [eot], dtype=np.uint16)
            tokens.append(ids)
            total += ids.size
        buffer.clear()

    for story in iter_stories(parquet_paths, limit=limit):
        buffer.append(story)
        if len(buffer) >= batch:
            flush()
    flush()

    stream = np.concatenate(tokens) if tokens else np.zeros(0, dtype=np.uint16)
    split = int(len(stream) * (1 - val_fraction))
    stream[:split].tofile(out_dir / "train.bin")
    stream[split:].tofile(out_dir / "val.bin")

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "train_tokens": int(split),
        "val_tokens": int(len(stream) - split),
        "end_of_text_id": int(eot),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class TokenStream:
    """Random fixed-length windows over a memory-mapped token file."""

    def __init__(self, path: Path, block_size: int) -> None:
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        if len(self.data) <= block_size + 1:
            raise ValueError(f"{path} holds too few tokens")

    def __len__(self) -> int:
        return len(self.data)

    def batch(self, batch_size: int, generator: np.random.Generator):
        import torch

        starts = generator.integers(
            0, len(self.data) - self.block_size - 1, size=batch_size
        )
        x = np.stack([self.data[i : i + self.block_size] for i in starts])
        y = np.stack([self.data[i + 1 : i + 1 + self.block_size] for i in starts])
        return (
            torch.from_numpy(x.astype(np.int64)),
            torch.from_numpy(y.astype(np.int64)),
        )

    def sequential(self, batch_size: int, offset: int = 0):
        """Deterministic windows, for evaluation and feature collection."""
        import torch

        stride = self.block_size
        starts = [
            offset + i * stride
            for i in range(batch_size)
            if offset + i * stride + stride + 1 <= len(self.data)
        ]
        if not starts:
            return None
        x = np.stack([self.data[i : i + stride] for i in starts])
        y = np.stack([self.data[i + 1 : i + 1 + stride] for i in starts])
        return (
            torch.from_numpy(x.astype(np.int64)),
            torch.from_numpy(y.astype(np.int64)),
        )
