"""Train BOAT from random initialization on a plain-text corpus."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from boat.config import ModelConfig
from boat.model import BOATModel
from boat.tokenizer import ByteBPETokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BOAT from scratch.")
    parser.add_argument("--input", default="data/train.txt", help="UTF-8 training corpus")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    if data.numel() <= block_size + 1:
        raise ValueError(
            f"Corpus has {data.numel()} tokens; need more than {block_size + 1}. "
            "Add more training text or reduce --block-size."
        )
    starts = torch.randint(0, data.numel() - block_size - 1, (batch_size,))
    x = torch.stack([data[start : start + block_size] for start in starts])
    y = torch.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: BOATModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    eval_batches: int,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_batches):
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses.append(float(loss.item()))
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.eval_interval < 1 or args.eval_batches < 1:
        raise ValueError("steps, batch-size, eval-interval and eval-batches must be positive")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate must be positive")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    corpus_path = Path(args.input)
    tokenizer_path = Path(args.tokenizer)
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Training corpus not found: {corpus_path}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}. Run scripts/train_tokenizer.py first."
        )

    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    text = corpus_path.read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text)
    if len(token_ids) < 20:
        raise ValueError("Training corpus is too small; provide a larger text corpus.")

    all_data = torch.tensor(token_ids, dtype=torch.long)
    split = max(1, int(0.98 * len(all_data)))
    train_data = all_data[:split]
    val_data = all_data[split:]
    if val_data.numel() <= args.block_size + 1:
        raise ValueError(
            "Validation split is too small for the selected block size. "
            "Use a larger corpus or a smaller --block-size."
        )

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
    )
    model = BOATModel(config).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Parameters: {parameter_count:,}")
    print(f"Tokens: {len(token_ids):,} | Vocabulary: {tokenizer.vocab_size:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = math.inf

    for step in range(1, args.steps + 1):
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = estimate_loss(
                model, train_data, val_data, args.batch_size,
                args.block_size, device, args.eval_batches
            )
            print(
                f"step {step:6d} | train {metrics['train']:.4f} "
                f"| val {metrics['val']:.4f}"
            )
            if metrics["val"] < best_val:
                best_val = metrics["val"]
                torch.save(
                    {
                        "model_config": config.to_dict(),
                        "model_state": model.state_dict(),
                        "step": step,
                        "val_loss": best_val,
                    },
                    output_dir / "boat-best.pt",
                )

        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    torch.save(
        {
            "model_config": config.to_dict(),
            "model_state": model.state_dict(),
            "step": args.steps,
            "val_loss": best_val,
        },
        output_dir / "boat-final.pt",
    )
    print(f"Training complete. Best validation loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
