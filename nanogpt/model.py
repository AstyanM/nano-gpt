"""Decoder-only GPT Transformer implemented without torch.nn or autograd."""

from __future__ import annotations

from pathlib import Path
import torch

from .nn import (
    CrossEntropyLoss,
    Dropout,
    Embedding,
    LayerNorm,
    Linear,
    Module,
    ReLU,
    Sequential,
    softmax,
)


class Head(Module):
    """One head of causal self-attention."""

    def __init__(
        self,
        head_size: int,
        n_embd: int,
        block_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.key = Linear(n_embd, head_size, bias=False)
        self.query = Linear(n_embd, head_size, bias=False)
        self.value = Linear(n_embd, head_size, bias=False)
        self.tril = torch.tril(torch.ones(block_size, block_size))
        self.dropout = Dropout(dropout)

        self._q: torch.Tensor | None = None
        self._k: torch.Tensor | None = None
        self._v: torch.Tensor | None = None
        self._probs: torch.Tensor | None = None
        self._wei: torch.Tensor | None = None

    def children(self) -> list[Module]:
        return [self.key, self.query, self.value, self.dropout]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        k = self.key(x)  # (B, T, hs)
        q = self.query(x)  # (B, T, hs)
        v = self.value(x)  # (B, T, hs)

        scores = q @ k.transpose(-2, -1) * (self.head_size**-0.5)  # (B, T, T)
        if self.tril.device != x.device:
            self.tril = self.tril.to(x.device)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        probs = softmax(scores, dim=-1)  # (B, T, T)
        wei = self.dropout(probs)
        out = wei @ v  # (B, T, hs)

        self._q = q
        self._k = k
        self._v = v
        self._probs = probs
        self._wei = wei
        return out

    def backward(self, dout: torch.Tensor) -> torch.Tensor:
        assert (
            self._q is not None
            and self._k is not None
            and self._v is not None
            and self._probs is not None
            and self._wei is not None
        ), "backward() called before forward()"

        dwei = dout @ self._v.transpose(-2, -1)  # (B, T, T)
        dv = self._wei.transpose(-2, -1) @ dout  # (B, T, hs)
        dprobs = self.dropout.backward(dwei)

        dot = (dprobs * self._probs).sum(dim=-1, keepdim=True)
        dscores = self._probs * (dprobs - dot)
        dscores = dscores * (self.head_size**-0.5)

        dq = dscores @ self._k  # (B, T, hs)
        dk = dscores.transpose(-2, -1) @ self._q  # (B, T, hs)

        return (
            self.query.backward(dq)
            + self.key.backward(dk)
            + self.value.backward(dv)
        )


class MultiHeadAttention(Module):
    """Multiple heads of causal self-attention in parallel."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        n_embd: int,
        block_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.heads = [
            Head(head_size, n_embd, block_size, dropout) for _ in range(num_heads)
        ]
        self.proj = Linear(n_embd, n_embd)
        self.dropout = Dropout(dropout)

    def children(self) -> list[Module]:
        return [*self.heads, self.proj, self.dropout]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

    def backward(self, dout: torch.Tensor) -> torch.Tensor:
        dconcat = self.proj.backward(self.dropout.backward(dout))
        dheads = torch.chunk(dconcat, len(self.heads), dim=-1)
        dx = self.heads[0].backward(dheads[0])
        for head, dh in zip(self.heads[1:], dheads[1:]):
            dx = dx + head.backward(dh)
        return dx


class FeedForward(Module):
    """Position-wise feed-forward network."""

    def __init__(self, n_embd: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = Sequential(
            Linear(n_embd, 4 * n_embd),
            ReLU(),
            Linear(4 * n_embd, n_embd),
            Dropout(dropout),
        )

    def children(self) -> list[Module]:
        return [self.net]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def backward(self, dout: torch.Tensor) -> torch.Tensor:
        return self.net.backward(dout)


class Block(Module):
    """Transformer block: pre-norm communication followed by computation."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert n_embd % n_head == 0, (
            f"n_embd ({n_embd}) must be divisible by n_head ({n_head})"
        )
        head_size = n_embd // n_head
        self.ln1 = LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_head, head_size, n_embd, block_size, dropout)
        self.ln2 = LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def children(self) -> list[Module]:
        return [self.ln1, self.sa, self.ln2, self.ffwd]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

    def backward(self, dout: torch.Tensor) -> torch.Tensor:
        dx1 = dout + self.ln2.backward(self.ffwd.backward(dout))
        dx = dx1 + self.ln1.backward(self.sa.backward(dx1))
        return dx


class GPT(Module):
    """Decoder-only GPT language model built from manual tensor modules."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 128,
        block_size: int = 32,
        n_head: int = 8,
        n_layer: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.block_size = block_size
        self.n_head = n_head
        self.n_layer = n_layer

        self.token_embedding_table = Embedding(vocab_size, n_embd)
        self.position_embedding_table = Embedding(block_size, n_embd)
        self.blocks = Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = LayerNorm(n_embd)
        self.lm_head = Linear(n_embd, vocab_size)
        self.loss_fn = CrossEntropyLoss()

    def children(self) -> list[Module]:
        return [
            self.token_embedding_table,
            self.position_embedding_table,
            self.blocks,
            self.ln_f,
            self.lm_head,
        ]

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, T = idx.shape
        assert T <= self.block_size, (
            f"Sequence length ({T}) exceeds block_size ({self.block_size})"
        )

        tok_emb = self.token_embedding_table(idx)  # (B, T, C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )  # (T, C)
        x = tok_emb + pos_emb  # (B, T, C)
        x = self.blocks(x)  # (B, T, C)
        x = self.ln_f(x)  # (B, T, C)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            loss = self.loss_fn(logits, targets)

        return logits, loss

    def backward(self) -> None:
        dlogits = self.loss_fn.backward()
        dx = self.lm_head.backward(dlogits)
        dx = self.ln_f.backward(dx)
        dx = self.blocks.backward(dx)
        self.token_embedding_table.backward(dx)
        self.position_embedding_table.backward(dx.sum(dim=0))

    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample `max_new_tokens` tokens conditioned on `idx`."""
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be > 0 or None, got {top_k}")

        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    idx_cond = idx[:, -self.block_size :]
                    logits, _ = self(idx_cond)
                    logits_last = logits[:, -1, :] / temperature  # (B, vocab_size)
                    if top_k is not None:
                        k = min(top_k, logits_last.shape[-1])
                        top_vals, _ = torch.topk(logits_last, k, dim=-1)
                        logits_last = logits_last.masked_fill(
                            logits_last < top_vals[:, -1].unsqueeze(-1),
                            float("-inf"),
                        )
                    probs = softmax(logits_last, dim=-1)  # (B, vocab_size)
                    idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
                    idx = torch.cat((idx, idx_next), dim=1)  # (B, T + 1)
        finally:
            if was_training:
                self.train()
        return idx

    def save(self, path: str | Path, chars: list[str] | None = None) -> None:
        """Save model config, CPU parameter tensors, and optional tokenizer chars."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": {
                    "vocab_size": self.vocab_size,
                    "n_embd": self.n_embd,
                    "block_size": self.block_size,
                    "n_head": self.n_head,
                    "n_layer": self.n_layer,
                },
                "params": [p.data.detach().cpu() for p in self.parameters()],
                "chars": chars,
            },
            out_path,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> tuple[GPT, list[str] | None]:
        """Load a checkpoint saved by `GPT.save` onto `device`."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**ckpt["config"], dropout=0.0)
        params = model.parameters()
        saved_params = ckpt["params"]
        if len(params) != len(saved_params):
            raise ValueError(
                f"Checkpoint parameter count mismatch: expected {len(params)}, got {len(saved_params)}"
            )
        with torch.no_grad():
            for param, saved in zip(params, saved_params):
                param.data.copy_(saved)
        model.to(device)
        return model, ckpt.get("chars")
