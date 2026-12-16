"""Configuration for the BOAT decoder-only Transformer."""

from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    block_size: int = 1024
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 for byte-level tokens")
        if self.block_size < 1:
            raise ValueError("block_size must be positive")
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_head < 1 or self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "ModelConfig":
        allowed = {"vocab_size", "block_size", "n_layer", "n_head", "n_embd", "dropout"}
        return cls(**{key: value for key, value in values.items() if key in allowed})
