"""Train the BOAT byte-level BPE tokenizer."""

import argparse
from pathlib import Path

from boat.tokenizer import ByteBPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BOAT's custom byte-level BPE tokenizer.")
    parser.add_argument("--input", default="data/train.txt")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--output", default="artifacts/tokenizer.json")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(f"Corpus not found: {source}")
    text = source.read_text(encoding="utf-8")
    tokenizer = ByteBPETokenizer.train([text], vocab_size=args.vocab_size)
    tokenizer.save(args.output)
    print(f"Saved {tokenizer.vocab_size:,} tokens to {args.output}")


if __name__ == "__main__":
    main()
