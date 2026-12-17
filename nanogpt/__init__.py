"""nanoGPT package: data utilities, manual nn building blocks, helpers, and reference PyTorch oracle."""

from .data import CharTokenizer, TextDataset
from .model import GPT, Block, FeedForward, Head, MultiHeadAttention
from .nn import (
    CrossEntropyLoss,
    Dropout,
    Embedding,
    LayerNorm,
    Linear,
    Module,
    Parameter,
    ReLU,
    Sequential,
    Tanh,
    softmax,
)
from .optim import SGD, AdamW
from .reference_gpt import ReferenceGPT, estimate_loss
from .utils import cmp_grad, get_device, set_seed

__all__ = [
    "CharTokenizer",
    "TextDataset",
    "Head",
    "MultiHeadAttention",
    "FeedForward",
    "Block",
    "GPT",
    "Parameter",
    "Module",
    "Linear",
    "Embedding",
    "LayerNorm",
    "ReLU",
    "Tanh",
    "Dropout",
    "Sequential",
    "CrossEntropyLoss",
    "softmax",
    "SGD",
    "AdamW",
    "ReferenceGPT",
    "estimate_loss",
    "get_device",
    "set_seed",
    "cmp_grad",
]
