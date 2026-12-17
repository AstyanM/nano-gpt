"""CLI for autoregressive text generation from a saved `GPT` checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import CharTokenizer
from .model import GPT
from .utils import get_device, set_seed

DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent / "checkpoints" / "gpt_1m.pt"
)


def sample(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    prompt: str = "",
    max_new_tokens: int = 400,
    temperature: float = 0.8,
    top_k: int | None = 20,
    seed: int | None = None,
    device: str | None = None,
) -> str:
    """Load a saved GPT checkpoint and generate text conditioned on `prompt`."""
    if seed is not None:
        set_seed(seed)

    dev = get_device(device)
    model, chars = GPT.load(checkpoint_path, device=dev)
    if chars is None:
        raise ValueError("Checkpoint does not contain tokenizer characters ('chars').")

    tokenizer = CharTokenizer(chars)
    if prompt:
        unknown = sorted(set(prompt) - set(tokenizer.stoi))
        if unknown:
            raise ValueError(f"Prompt contains characters outside vocabulary: {unknown}")
        idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=dev)
    else:
        idx = torch.zeros((1, 1), dtype=torch.long, device=dev)

    generated = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return tokenizer.decode(generated[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample text from a trained GPT checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20, help="<= 0 disables top-k filtering")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    text = sample(
        checkpoint_path=args.checkpoint,
        prompt=args.prompt.replace("\\n", "\n"),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        seed=args.seed,
        device=args.device,
    )
    print(text)


if __name__ == "__main__":
    main()
