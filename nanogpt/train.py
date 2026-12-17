"""Full from-scratch GPT training loop with diagnostics on Tiny Shakespeare."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from .data import TextDataset
from .model import GPT
from .nn import Parameter
from .optim import AdamW
from .utils import get_device, set_seed


DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "Shakespeare.txt"


def save_training_curves(history: dict[str, list[float]], plot_path: Path) -> None:
    """Save a 3-panel summary figure (loss, grad_norm, update/data ratio) to `plot_path`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    # 1. Loss curves
    ax = axes[0]
    step_losses = history["step_losses"]
    ax.plot(range(len(step_losses)), step_losses, color="tab:blue", alpha=0.2, label="batch train")
    ax.plot(history["eval_steps"], history["train_losses"], "-o", markersize=3, label="eval train")
    ax.plot(history["eval_steps"], history["val_losses"], "-o", markersize=3, label="eval val")
    ax.axhline(2.06, color="gray", linestyle="--", linewidth=1, label="plan ref (2.06)")
    ax.axhline(1.61, color="green", linestyle=":", linewidth=1, label="notebook ref (1.61)")
    ax.set_title("Loss (train vs val)")
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Gradient L2 norm
    ax = axes[1]
    ax.plot(history["eval_steps"], history["grad_norms"], "-o", markersize=3, color="tab:orange")
    ax.set_title("Global gradient norm")
    ax.set_xlabel("step")
    ax.set_ylabel("L2 norm")
    ax.grid(True, alpha=0.3)

    # 3. Update-to-data ratio (log10)
    ax = axes[2]
    ax.plot(history["eval_steps"], history["ud_log10"], "-o", markersize=3, color="tab:purple")
    ax.axhline(-3.0, color="black", linestyle="--", linewidth=1, label="target (-3.0)")
    ax.set_title("Mean log10(update / data)")
    ax.set_xlabel("step")
    ax.set_ylabel("log10 ratio")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)


def estimate_loss(
    model: GPT,
    dataset: TextDataset,
    eval_iters: int,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Estimate average train and validation loss over `eval_iters` batches."""
    out: dict[str, float] = {}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for split in ("train", "val"):
                losses = torch.zeros(eval_iters)
                for k in range(eval_iters):
                    xb, yb = dataset.get_batch(split, block_size, batch_size, device)
                    _, loss = model(xb, yb)
                    assert loss is not None
                    losses[k] = loss.item()
                out[split] = float(losses.mean().item())
    finally:
        if was_training:
            model.train()
    return out


def compute_diagnostics(
    params: list[Parameter],
    prev_2d: list[torch.Tensor],
) -> tuple[float, float]:
    """Compute global gradient L2 norm and mean log10(update/data) ratio on 2D weights."""
    sq_sum = 0.0
    for param in params:
        sq_sum += float((param.grad * param.grad).sum().item())
    grad_norm = sq_sum**0.5

    params_2d = [p for p in params if p.data.ndim == 2]
    if not params_2d:
        return grad_norm, float("nan")

    ud_ratios: list[float] = []
    for param, prev in zip(params_2d, prev_2d):
        update_std = (param.data - prev).std().clamp(min=1e-12)
        data_std = param.data.std().clamp(min=1e-12)
        ud_ratios.append(float(torch.log10(update_std / data_std).item()))

    ud_log10 = sum(ud_ratios) / len(ud_ratios)
    return grad_norm, ud_log10


def train(
    data_path: str | Path = DEFAULT_DATA_PATH,
    batch_size: int = 32,
    block_size: int = 64,
    n_embd: int = 64,
    n_head: int = 4,
    n_layer: int = 4,
    dropout: float = 0.1,
    max_iters: int = 2000,
    eval_interval: int = 200,
    eval_iters: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    seed: int = 1337,
    max_new_tokens: int = 300,
    device: str | None = None,
    plot_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
) -> GPT:
    """Train a from-scratch GPT model under torch.no_grad() and sample text."""
    set_seed(seed)
    dev = get_device(device)
    dataset = TextDataset.from_file(data_path)

    model = GPT(
        vocab_size=dataset.vocab_size,
        n_embd=n_embd,
        block_size=block_size,
        n_head=n_head,
        n_layer=n_layer,
        dropout=dropout,
    )
    model.to(dev)
    params = model.parameters()
    optimizer = AdamW(params, lr=lr, weight_decay=weight_decay)

    total_params = sum(p.numel() for p in params)
    print(
        f"Training GPT on {dev} | {total_params:,} params | "
        f"vocab_size={dataset.vocab_size} | block_size={block_size}"
    )

    model.train()
    steps_since_log = 0
    best_val_loss = float("inf")
    best_step = -1
    t_start = time.perf_counter()
    history: dict[str, list[float]] = {
        "step_losses": [],
        "eval_steps": [],
        "train_losses": [],
        "val_losses": [],
        "grad_norms": [],
        "ud_log10": [],
    }

    with torch.no_grad():
        for step in range(max_iters):
            xb, yb = dataset.get_batch("train", block_size, batch_size, dev)
            optimizer.zero_grad()
            _, loss = model(xb, yb)
            assert loss is not None
            history["step_losses"].append(float(loss.item()))
            model.backward()

            is_log = (step % eval_interval == 0) or (step == max_iters - 1)
            prev_2d = [p.data.clone() for p in params if p.data.ndim == 2] if is_log else []

            optimizer.step()
            steps_since_log += 1

            if is_log:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                ms_per_iter = (time.perf_counter() - t_start) * 1000.0 / steps_since_log
                grad_norm, ud_log10 = compute_diagnostics(params, prev_2d)
                losses = estimate_loss(
                    model=model,
                    dataset=dataset,
                    eval_iters=eval_iters,
                    block_size=block_size,
                    batch_size=batch_size,
                    device=dev,
                )
                if checkpoint_path is not None and losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    best_step = step
                    model.save(checkpoint_path, chars=dataset.tokenizer.chars)
                print(
                    f"step {step:4d}/{max_iters} | "
                    f"train {losses['train']:.4f} | val {losses['val']:.4f} | "
                    f"grad_norm {grad_norm:.3f} | ud_log10 {ud_log10:.2f} | "
                    f"{ms_per_iter:.1f} ms/iter"
                )
                history["eval_steps"].append(float(step))
                history["train_losses"].append(losses["train"])
                history["val_losses"].append(losses["val"])
                history["grad_norms"].append(grad_norm)
                history["ud_log10"].append(ud_log10)
                steps_since_log = 0
                t_start = time.perf_counter()

    if plot_path is not None:
        out_plot = Path(plot_path)
        save_training_curves(history, out_plot)
        print(f"\nSaved training curves to {out_plot}")

    if checkpoint_path is not None and best_step >= 0:
        print(
            f"\nSaved best checkpoint (step {best_step}, val_loss={best_val_loss:.4f}) "
            f"to {Path(checkpoint_path)}"
        )

    if max_new_tokens > 0:
        context = torch.zeros((1, 1), dtype=torch.long, device=dev)
        generated = model.generate(context, max_new_tokens=max_new_tokens)
        print("\n--- Sample ---")
        print(dataset.tokenizer.decode(generated[0]))

    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train from-scratch GPT on Tiny Shakespeare")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--plot-path", type=Path, default=None)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    args = parser.parse_args()

    train(
        data_path=args.data_path,
        batch_size=args.batch_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
        max_iters=args.max_iters,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        plot_path=args.plot_path,
        checkpoint_path=args.checkpoint_path,
    )


if __name__ == "__main__":
    main()
