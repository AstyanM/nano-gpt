# nano-gpt

A character-level, decoder-only GPT Transformer built **from scratch** on top of raw `torch.Tensor` operations — without `torch.nn`, PyTorch autograd (`loss.backward()`), or `torch.optim`.

This repository follows Andrej Karpathy's *Zero to Hero* series (from `micrograd` and `makemore` to `Let's build GPT`) and extends it by deriving and implementing the full manual backward pass and optimizer for the Transformer architecture under `torch.no_grad()`.

## What's built from scratch

- **Core layers (`nanogpt/nn.py`)**: `Parameter`, `Module`, `Linear` (2D/3D), `Embedding` (vectorized backward), `LayerNorm` (3D), `ReLU`, `Tanh`, `Dropout`, `Sequential`, numerically stable `softmax`, and `CrossEntropyLoss` — each with explicit `forward()` and `backward()`.
- **GPT architecture (`nanogpt/model.py`)**: causal self-attention (`Head`), `MultiHeadAttention`, `FeedForward`, pre-norm residual `Block`, and `GPT` (`forward`, manual `backward`, checkpoint `save`/`load`, and autoregressive `generate` with `temperature` and `top_k`).
- **Optimizers (`nanogpt/optim.py`)**: `SGD` and `AdamW` (momentum, second moment, bias correction, and decoupled weight decay) under `torch.no_grad()`.
- **Data, training & sampling (`nanogpt/data.py`, `nanogpt/train.py`, `nanogpt/sample.py`)**: character-level tokenizer and dataset loader for Tiny Shakespeare, training loop with validation loss, gradient norm, `log10(update / data)` diagnostics, curve plotting, best-validation checkpointing, and CLI text generation.

## Repository structure

```text
nanogpt/
├── data.py           # CharTokenizer and TextDataset (train/val splits & batching)
├── nn.py             # Manual forward/backward tensor layers and CrossEntropyLoss
├── model.py          # Decoder-only GPT (forward, manual backward, generate)
├── optim.py          # Manual SGD and AdamW optimizers
├── train.py          # Training loop, diagnostics, curve plotting, and best-val checkpointing
├── sample.py         # CLI text generation from saved checkpoints (temperature / top-k)
├── utils.py          # Device selection, seeding, and gradient comparison (cmp_grad)
├── reference_gpt.py  # PyTorch torch.nn oracle used to verify manual gradients
└── micrograd/        # Scalar autograd engine from the micrograd intro
checkpoints/          # Pretrained 1M-parameter checkpoint (gpt_1m.pt)
notebooks/            # Step-by-step study notebooks (micrograd -> makemore -> GPT)
data/                 # names.txt and Shakespeare.txt
tests/                # PyTorch parity test suite (nn, GPT, SGD/AdamW)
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
  --max-new-tokens 1000 --plot-path notebooks/figures/training_curves_1m.png \
  --checkpoint-path checkpoints/gpt_1m.pt
```

Generate text from the pretrained checkpoint:

```bash
python -m nanogpt.sample \
  --checkpoint checkpoints/gpt_1m.pt \
  --prompt "ROMEO:\n" \
  --max-new-tokens 400 \
  --temperature 0.8 \
  --top-k 20
```

Run the PyTorch parity test suite:

```bash
pytest -v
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

## Validation & Benchmark vs PyTorch

Numerical parity and performance benchmarks comparing the manual implementation against `ReferenceGPT` (`torch.nn` + autograd + `torch.optim.AdamW`) are reproduced in [notebooks/gpt_comparison.ipynb](notebooks/gpt_comparison.ipynb).

### Gradient accuracy (`max_abs_diff`)

| Component | CPU (`float64`) | CUDA (`float32`) |
| --- | --- | --- |
| `Linear (3D)` | `3.553e-15` | `0.000e+00` |
| `Embedding` | `0.000e+00` | `1.192e-07` |
| `LayerNorm (3D)` | `3.553e-15` | `1.907e-06` |
| `CrossEntropyLoss (3D)` | `8.674e-19` | `6.985e-10` |
| `GPT (full)` | `1.735e-17` | `1.490e-08` |

### Training parity (10 `AdamW` steps, identical init & batches)

| Backend | Steps | Max loss diff | Max weight diff |
| --- | --- | --- | --- |
| CPU (`float64`) | 10 | `8.882e-16` | `2.422e-14` |
| CUDA (`float32`) | 10 | `4.768e-07` | `2.384e-06` |

### Performance (1M-parameter config on CUDA)

Measured on `NVIDIA GeForce RTX 5070 Laptop GPU` (`batch_size=64`, `block_size=64`, `n_embd=128`, `n_head=8`, `n_layer=5`, `dropout=0.1`, 50 timed iterations after 10 warmup steps):

| Implementation | Params | ms/iter | Ratio |
| --- | --- | --- | --- |
| `GPT` (manual) + `AdamW` (manual) | `1,014,593` | `66.03` | `1.64x` |
| `ReferenceGPT` + `torch.optim.AdamW` | `1,014,593` | `40.23` | `1.00x` |

The `1.64x` overhead comes from Python-level orchestration of `backward()` and per-parameter `AdamW` updates, unfused elementary tensor operations in `LayerNorm`, `softmax`, and `CrossEntropyLoss`, and the sequential Python loop over the 8 attention heads per block (`5 × 8 = 40` `Head` calls) in `MultiHeadAttention`.
