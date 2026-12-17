<div align="center">
  <h1>Nano GPT</h1>
  <h3>GPT Transformer Built From Scratch - Manual Backprop &amp; AdamW</h3>

  <p>
    <a href="https://github.com/AstyanM/nano-gpt/actions/workflows/tests.yml">
      <img alt="CI" src="https://github.com/AstyanM/nano-gpt/actions/workflows/tests.yml/badge.svg" />
    </a>
    <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
    <img alt="PyTorch Raw Tensors" src="https://img.shields.io/badge/PyTorch-Raw%20Tensors-EE4C2C?logo=pytorch&logoColor=white" />
    <img alt="pytest Parity Suite" src="https://img.shields.io/badge/pytest-Parity%20Suite-0A9EDC?logo=pytest&logoColor=white" />
    <img alt="License MIT" src="https://img.shields.io/badge/License-MIT-E29B35" />
  </p>
</div>

---

## Overview

**nano-gpt** implements a decoder-only GPT Transformer directly on raw `torch.Tensor` operations under `torch.no_grad()`, without `torch.nn`, PyTorch autograd (`loss.backward()`), or `torch.optim`. Extending Andrej Karpathy's *Zero to Hero* series, it derives the complete manual backward pass and `AdamW` optimizer and verifies numerical parity against a PyTorch oracle down to machine precision.

---

## Architecture & What's Built From Scratch

```mermaid
flowchart LR
    Tokens["Input Tokens (B, T)"] --> Emb["Token + Pos Embedding"]
    Emb --> Block["N × Pre-Norm Block<br/>(LN → Causal MHA → LN → FFN)"]
    Block --> Head["Final LN + LM Head"]
    Head --> Loss["CrossEntropyLoss"]
    Loss -. "Manual backward() + AdamW<br/>(torch.no_grad)" .-> Emb
```

- **Core layers (`nanogpt/nn.py`)**: `Parameter`, `Module`, `Linear` (2D/3D), `Embedding` (`index_add_` backward), `LayerNorm` (3D), `ReLU`, `Tanh`, `Dropout`, `Sequential`, numerically stable `softmax`, and `CrossEntropyLoss` — each with explicit `forward()` and `backward()`.
- **GPT Transformer (`nanogpt/model.py`)**: causal self-attention (`Head`), `MultiHeadAttention`, `FeedForward`, pre-norm residual `Block`, and `GPT` (`forward`, manual `backward`, `save`/`load`, and autoregressive `generate` with `temperature` and `top_k`).
- **Optimizers (`nanogpt/optim.py`)**: manual `SGD` and `AdamW` (first/second moments, bias correction, and decoupled weight decay) under `torch.no_grad()`.
- **Training & CLI (`nanogpt/train.py`, `nanogpt/sample.py`, `nanogpt/data.py`)**: character tokenizer and dataset splits for Tiny Shakespeare, training loop with gradient-norm and `log10(update / data)` diagnostics, curve plotting, best-validation checkpointing, and sampling CLI.

---

## Results (Tiny Shakespeare)

Trained with 100% manual backprop and manual `AdamW` on CUDA (`1,014,593` parameters, `block_size=64`, `5,000` steps): **Train loss `1.35`** · **Best val loss `1.55`** (`1.58` final).

<div align="center">
  <img src="notebooks/figures/training_curves_1m.png" alt="Training curves" width="100%" />
</div>

<details>
<summary>Generated Shakespeare sample (1M checkpoint)</summary>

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

</details>

---

## Validation & Benchmark vs PyTorch

Full parity checks and benchmarks against `ReferenceGPT` (`torch.nn` + autograd + `torch.optim.AdamW`) are in [notebooks/gpt_comparison.ipynb](notebooks/gpt_comparison.ipynb).

### Numerical Parity

| Check | CPU (`float64`) | CUDA (`float32`) |
| :--- | :---: | :---: |
| `GPT (full)` max gradient diff | `1.735e-17` | `1.490e-08` |
| 10-step `AdamW` max loss diff | `8.882e-16` | `4.768e-07` |
| 10-step `AdamW` max weight diff | `2.422e-14` | `2.384e-06` |

<details>
<summary>Per-layer gradient accuracy breakdown</summary>

| Component | CPU (`float64`) | CUDA (`float32`) |
| :--- | :---: | :---: |
| `Linear (3D)` | `3.553e-15` | `0.000e+00` |
| `Embedding` | `0.000e+00` | `1.192e-07` |
| `LayerNorm (3D)` | `3.553e-15` | `1.907e-06` |
| `CrossEntropyLoss (3D)` | `8.674e-19` | `6.985e-10` |
| `GPT (full)` | `1.735e-17` | `1.490e-08` |

</details>

### CUDA Performance (`NVIDIA GeForce RTX 5070 Laptop GPU`)

Measured on the 1M-parameter config (`batch_size=64`, `block_size=64`, `n_embd=128`, `n_head=8`, `n_layer=5`, `dropout=0.1`, 50 timed iterations after 10 warmup steps):

| Implementation | Params | ms/iter | Ratio |
| :--- | :---: | :---: | :---: |
| `GPT` (manual) + `AdamW` (manual) | `1,014,593` | `66.03` | `1.64x` |
| `ReferenceGPT` + `torch.optim.AdamW` | `1,014,593` | `40.23` | `1.00x` |

The `1.64x` overhead comes from Python-level orchestration of `backward()` and per-parameter `AdamW` updates, unfused tensor ops (`LayerNorm`, `softmax`, `CrossEntropyLoss`), and looping over the 8 heads per block in `MultiHeadAttention`.

---

## Quick Start

```bash
# Install dependencies and editable package
uv sync
uv pip install --no-deps -e .

# Generate text from the pretrained 1M checkpoint
python -m nanogpt.sample \
  --checkpoint checkpoints/gpt_1m.pt \
  --prompt "ROMEO:\n" \
  --max-new-tokens 400 \
  --temperature 0.8 \
  --top-k 20

# Run a lightweight training run (~211k parameters) and run the parity test suite
python -m nanogpt.train
pytest -v
```

<details>
<summary>Reproduce the 1M-parameter training run</summary>

```bash
python -u -m nanogpt.train \
  --batch-size 64 --block-size 64 --n-embd 128 --n-head 8 --n-layer 5 \
  --dropout 0.1 --lr 1e-3 --weight-decay 0.01 \
  --max-iters 5000 --eval-interval 150 --eval-iters 30 \
  --max-new-tokens 1000 --plot-path notebooks/figures/training_curves_1m.png \
  --checkpoint-path checkpoints/gpt_1m.pt
```

</details>

---

## Repository Structure

```text
nanogpt/        # Manual nn layers, GPT Transformer, SGD/AdamW, training & sampling CLIs, PyTorch oracle
checkpoints/    # Pretrained 1M-parameter checkpoint (gpt_1m.pt)
tests/          # PyTorch parity test suite (nn, GPT, SGD/AdamW)
notebooks/      # Comparison benchmark notebook and Karpathy Zero-to-Hero study notebooks
data/           # names.txt and Shakespeare.txt
```
