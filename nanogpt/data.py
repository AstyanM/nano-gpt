"""Character-level tokenization and batch loading utilities."""

from __future__ import annotations

from pathlib import Path
import torch


class CharTokenizer:
    """Simple character-level tokenizer mapping unique characters to integer IDs."""

    def __init__(self, chars: list[str] | str) -> None:
        self.chars = sorted(set(chars))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        """Build a tokenizer from the unique characters occurring in `text`."""
        return cls(text)

    def encode(self, text: str) -> list[int]:
        """Encode a string into a list of integer token IDs."""
        return [self.stoi[ch] for ch in text]

    def decode(self, indices: list[int] | torch.Tensor) -> str:
        """Decode a sequence of integer token IDs back into a string."""
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        return "".join(self.itos[i] for i in indices)


class TextDataset:
    """Holds encoded train/validation splits and samples contiguous blocks."""

    def __init__(
        self,
        text: str,
        train_ratio: float = 0.9,
        tokenizer: CharTokenizer | None = None,
    ) -> None:
        if not 0.0 < train_ratio < 1.0:
            raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")

        self.tokenizer = tokenizer if tokenizer is not None else CharTokenizer.from_text(text)
        self.vocab_size = self.tokenizer.vocab_size
        self.data = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)

        n = int(train_ratio * len(self.data))
        self.train_data = self.data[:n]
        self.val_data = self.data[n:]

    @classmethod
    def from_file(cls, path: str | Path, train_ratio: float = 0.9) -> TextDataset:
        """Load a UTF-8 text file and construct a `TextDataset`."""
        text = Path(path).read_text(encoding="utf-8")
        return cls(text, train_ratio=train_ratio)

    def get_batch(
        self,
        split: str,
        block_size: int,
        batch_size: int,
        device: str | torch.device = "cpu",
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a random batch of `(x, y)` sequences of shape `(batch_size, block_size)`."""
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")

        data = self.train_data if split == "train" else self.val_data
        if len(data) <= block_size:
            raise ValueError(
                f"Dataset split {split!r} length ({len(data)}) must exceed block_size ({block_size})"
            )

        ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
        x = torch.stack([data[i : i + block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
        target_device = torch.device(device)
        return x.to(target_device), y.to(target_device)
