# nano-gpt

A character-level, decoder-only GPT Transformer built **from scratch** on top of raw `torch.Tensor` operations — without `torch.nn`, PyTorch autograd (`loss.backward()`), or `torch.optim`.

This repository follows Andrej Karpathy's *Zero to Hero* series (from `micrograd` and `makemore` to `Let's build GPT`) and extends it by deriving and implementing the full manual backward pass and optimizer for the Transformer architecture under `torch.no_grad()`.

## What's built from scratch

- **Core layers (`nanogpt/nn.py`)**: `Parameter`, `Module`, `Linear` (2D/3D), `Embedding` (vectorized backward), `LayerNorm` (3D), `ReLU`, `Tanh`, `Dropout`, `Sequential`, numerically stable `softmax`, and `CrossEntropyLoss` — each with explicit `forward()` and `backward()`.
- **GPT architecture (`nanogpt/model.py`)**: causal self-attention (`Head`), `MultiHeadAttention`, `FeedForward`, pre-norm residual `Block`, and `GPT` (`forward`, manual `backward`, and autoregressive `generate`).
- **Optimizers (`nanogpt/optim.py`)**: `SGD` and `AdamW` (momentum, second moment, bias correction, and decoupled weight decay) under `torch.no_grad()`.
- **Data & training (`nanogpt/data.py`, `nanogpt/train.py`)**: character-level tokenizer and dataset loader for Tiny Shakespeare, training loop with validation loss, gradient norm, `log10(update / data)` diagnostics, and curve plotting.

## Repository structure

```text
nanogpt/
├── data.py           # CharTokenizer and TextDataset (train/val splits & batching)
├── nn.py             # Manual forward/backward tensor layers and CrossEntropyLoss
├── model.py          # Decoder-only GPT (forward, manual backward, generate)
├── optim.py          # Manual SGD and AdamW optimizers
├── train.py          # Training loop, diagnostics, curve plotting, and text sampling
├── utils.py          # Device selection, seeding, and gradient comparison (cmp_grad)
├── reference_gpt.py  # PyTorch torch.nn oracle used to verify manual gradients
└── micrograd/        # Scalar autograd engine from the micrograd intro
notebooks/            # Step-by-step study notebooks (micrograd -> makemore -> GPT)
data/                 # names.txt and Shakespeare.txt
```

## Quickstart

Install the package in editable mode (using `uv`):

```bash
uv sync
uv pip install --no-deps -e .
```

Run a lightweight training run on Tiny Shakespeare (~211k parameters):

```bash
python -m nanogpt.train
```

Run the ~1M-parameter configuration and save training curves:

```bash
python -u -m nanogpt.train \
  --batch-size 64 --block-size 64 --n-embd 128 --n-head 8 --n-layer 5 \
  --dropout 0.1 --lr 1e-3 --weight-decay 0.01 \
  --max-iters 5000 --eval-interval 150 --eval-iters 30 \
  --max-new-tokens 1000 --plot-path notebooks/figures/training_curves_1m.png
```

## Results (Tiny Shakespeare)

Trained with 100% manual backprop and manual `AdamW` on CUDA (`1,014,593` parameters, `block_size=64`, `5,000` steps):

- **Train loss**: `1.35`
- **Validation loss**: `1.55` (best) / `1.58` (final)

![Training curves](notebooks/figures/training_curves_1m.png)

### Generated sample

```text
CLIFFORD:
I did not thus discourse!

HASTINGS:
Believed;
Let me be touch'd of they, let's abseement.

DUKE OF YORK:
'Clown careter the serves and all to him,
He shall corruel pity me ground to from myself!
Four daughter to tell I here something up graze.

WARWICK:
Whose respect talk a kiss obedPard!
That them a kill unform comes of coard.

DUKE VINCENTIO:
What is thy fame, are seeming a'll fair,
See he unsul, Morta, 'tis with King What noble Oxfast;
So hope, so mighty gold of the yours,
And but what Warwicksary God's realerge Laurence.

MENENIUS:
Who is report to his pould a count,
With queen's all hopes to him. For him, good making
That when you are-fairer, is no law earth.
```
