"""A compact byte-level BPE tokenizer implemented with the Python standard library."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


class ByteBPETokenizer:
    """Byte-level BPE tokenizer; all UTF-8 input is representable."""

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = list(merges or [])
        self._rebuild_vocab()

    def _rebuild_vocab(self) -> None:
        self.vocab: list[bytes] = [bytes([value]) for value in range(256)]
        for left, right in self.merges:
            if left >= len(self.vocab) or right >= len(self.vocab):
                raise ValueError("Merge references a token that has not been created")
            self.vocab.append(self.vocab[left] + self.vocab[right])
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 4096) -> "ByteBPETokenizer":
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")

        sequences = [list(text.encode("utf-8")) for text in texts if text]
        if not sequences:
            raise ValueError("Tokenizer training requires at least one non-empty text")

        merges: list[tuple[int, int]] = []
        next_id = 256

        while next_id < vocab_size:
            counts: dict[tuple[int, int], int] = {}
            for sequence in sequences:
                for pair in zip(sequence, sequence[1:]):
                    counts[pair] = counts.get(pair, 0) + 1

            if not counts:
                break

            best_pair, frequency = max(
                counts.items(),
                key=lambda item: (item[1], -item[0][0], -item[0][1]),
            )
            if frequency < 2:
                break

            left, right = best_pair
            merges.append(best_pair)
            updated: list[list[int]] = []

            for sequence in sequences:
                result: list[int] = []
                index = 0
                while index < len(sequence):
                    if (
                        index + 1 < len(sequence)
                        and sequence[index] == left
                        and sequence[index + 1] == right
                    ):
                        result.append(next_id)
                        index += 2
                    else:
                        result.append(sequence[index])
                        index += 1
                updated.append(result)

            sequences = updated
            next_id += 1

        return cls(merges)

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))
        for rank, (left, right) in enumerate(self.merges):
            merged: list[int] = []
            index = 0
            while index < len(tokens):
                if (
                    index + 1 < len(tokens)
                    and tokens[index] == left
                    and tokens[index + 1] == right
                ):
                    merged.append(256 + rank)
                    index += 2
                else:
                    merged.append(tokens[index])
                    index += 1
            tokens = merged
        return tokens

    def decode(self, token_ids: Iterable[int]) -> str:
        output = bytearray()
        for token_id in token_ids:
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"Token ID out of range: {token_id}")
            output.extend(self.vocab[token_id])
        return output.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format": "boat-byte-bpe-v1", "merges": self.merges}
        target.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "boat-byte-bpe-v1":
            raise ValueError("Unsupported tokenizer format")
        merges = [tuple(pair) for pair in payload["merges"]]
        return cls(merges)
