"""Manual tensor-level neural network building blocks without torch.nn or autograd."""

from __future__ import annotations

from collections.abc import Iterator
import torch


class Parameter:
    """Trainable tensor parameter holding data and manually accumulated gradients."""

    def __init__(self, data: torch.Tensor) -> None:
        self.data = data.detach()
        self.grad = torch.zeros_like(self.data)

    @property
    def shape(self) -> torch.Size:
        return self.data.shape

    def numel(self) -> int:
        return self.data.numel()

    def zero_grad(self) -> None:
        self.grad.zero_()

    def to(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Parameter:
        self.data = self.data.to(device=device, dtype=dtype)
        self.grad = self.grad.to(device=device, dtype=dtype)
        return self

    def __repr__(self) -> str:
        return f"Parameter(shape={tuple(self.data.shape)}, dtype={self.data.dtype})"


class Module:
    """Minimal base class for manual forward/backward modules."""

    def __init__(self) -> None:
        self.training: bool = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def backward(self, *args, **kwargs):
        raise NotImplementedError

    def children(self) -> list[Module]:
        return []

    def parameters(self) -> list[Parameter]:
        return [p for child in self.children() for p in child.parameters()]

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.zero_grad()

    def train(self, mode: bool = True) -> Module:
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self) -> Module:
        return self.train(False)

    def to(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Module:
        for param in self.parameters():
            param.to(device=device, dtype=dtype)
        return self


class Linear(Module):
    """Affine linear transformation y = x @ W (+ b) supporting arbitrary leading dims."""

    def __init__(
        self,
        fan_in: int,
        fan_out: int,
        bias: bool = True,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.weight = Parameter(
            torch.randn((fan_in, fan_out), generator=generator) / (fan_in**0.5)
        )
        self.bias = Parameter(torch.zeros(fan_out)) if bias else None
        self._x: torch.Tensor | None = None

    def parameters(self) -> list[Parameter]:
        return [self.weight] + ([] if self.bias is None else [self.bias])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._x = x
        out = x @ self.weight.data
        if self.bias is not None:
            out = out + self.bias.data
        return out

    def backward(self, dout: torch.Tensor) -> torch.Tensor:
        assert self._x is not None, "backward() called before forward()"
        x_2d = self._x.reshape(-1, self._x.shape[-1])
        dout_2d = dout.reshape(-1, dout.shape[-1])
        self.weight.grad += x_2d.T @ dout_2d
        if self.bias is not None:
            self.bias.grad += dout_2d.sum(dim=0)
        return dout @ self.weight.data.T


class Embedding(Module):
    """Lookup table mapping integer indices to dense embedding vectors."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.weight = Parameter(
            torch.randn((num_embeddings, embedding_dim), generator=generator)
        )
        self._idx: torch.Tensor | None = None

    def parameters(self) -> list[Parameter]:
        return [self.weight]

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        self._idx = idx
        return self.weight.data[idx]

    def backward(self, dout: torch.Tensor) -> None:
        assert self._idx is not None, "backward() called before forward()"
        self.weight.grad.index_add_(
            0,
            self._idx.reshape(-1),
            dout.reshape(-1, dout.shape[-1]),
        )
        return None


class ReLU(Module):
    """Element-wise Rectified Linear Unit activation."""

    def __init__(self) -> None:
        super().__init__()
        self._mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._mask = x > 0
        return torch.clamp(x, min=0)

    def backward(self, dout: torch.Tensor) -> torch.Tensor:
        assert self._mask is not None, "backward() called before forward()"
        return dout * self._mask


class Tanh(Module):
    """Element-wise hyperbolic tangent activation."""

    def __init__(self) -> None:
        super().__init__()
        self._out: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._out = torch.tanh(x)
        return self._out

    def backward(self, dout: torch.Tensor) -> torch.Tensor:
        assert self._out is not None, "backward() called before forward()"
        return dout * (1.0 - self._out**2)


class Dropout(Module):
    """Inverted dropout regularization layer."""

    def __init__(self, p: float = 0.0, generator: torch.Generator | None = None) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Dropout probability p must be in [0, 1), got {p}")
        self.p = p
        self._generator = generator
        self._mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            self._mask = None
            return x
        keep_prob = 1.0 - self.p
        rand = torch.rand(
            x.shape,
            device=x.device,
            dtype=x.dtype,
            generator=self._generator,
        )
        self._mask = (rand >= self.p).to(dtype=x.dtype) / keep_prob
        return x * self._mask

    def backward(self, dout: torch.Tensor) -> torch.Tensor:
        return dout if self._mask is None else dout * self._mask


class Sequential(Module):
    """Sequential container chaining modules in forward and reverse in backward."""

    def __init__(self, *layers: Module | list[Module] | tuple[Module, ...]) -> None:
        super().__init__()
        if len(layers) == 1 and isinstance(layers[0], (list, tuple)):
            self.layers: list[Module] = list(layers[0])
        else:
            self.layers = list(layers)  # type: ignore[arg-type]

    def children(self) -> list[Module]:
        return self.layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def backward(self, dout: torch.Tensor) -> torch.Tensor | None:
        grad: torch.Tensor | None = dout
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def __getitem__(self, idx: int) -> Module:
        return self.layers[idx]

    def __len__(self) -> int:
        return len(self.layers)

    def __iter__(self) -> Iterator[Module]:
        return iter(self.layers)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax implemented with elementary tensor ops."""
    x_max = x.max(dim=dim, keepdim=True).values
    exps = torch.exp(x - x_max)
    return exps / exps.sum(dim=dim, keepdim=True)


class CrossEntropyLoss(Module):
    """Cross-entropy loss over arbitrary leading dimensions (*, V) and targets (*,)."""

    def __init__(self) -> None:
        super().__init__()
        self._logits_shape: torch.Size | None = None
        self._probs: torch.Tensor | None = None
        self._targets: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        self._logits_shape = logits.shape
        logits_2d = logits.reshape(-1, logits.shape[-1])
        targets_1d = targets.reshape(-1)

        max_logits = logits_2d.max(dim=-1, keepdim=True).values
        shifted = logits_2d - max_logits
        exps = torch.exp(shifted)
        sum_exps = exps.sum(dim=-1, keepdim=True)
        probs = exps / sum_exps
        log_probs = shifted - torch.log(sum_exps)

        n = targets_1d.shape[0]
        loss = -log_probs[torch.arange(n, device=logits.device), targets_1d].mean()

        self._probs = probs
        self._targets = targets_1d
        return loss

    def backward(self) -> torch.Tensor:
        assert (
            self._probs is not None
            and self._targets is not None
            and self._logits_shape is not None
        ), "backward() called before forward()"
        n = self._targets.shape[0]
        dlogits = self._probs.clone()
        dlogits[torch.arange(n, device=dlogits.device), self._targets] -= 1.0
        dlogits /= n
        return dlogits.reshape(self._logits_shape)


class LayerNorm(Module):
    """Layer normalization over the last dimension (*, C) using biased variance."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.gamma = Parameter(torch.ones(dim))
        self.beta = Parameter(torch.zeros(dim))
        self._xhat: torch.Tensor | None = None
        self._inv_std: torch.Tensor | None = None

    def parameters(self) -> list[Parameter]:
        return [self.gamma, self.beta]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        diff = x - mean
        var = (diff**2).mean(dim=-1, keepdim=True)
        inv_std = (var + self.eps) ** -0.5
        xhat = diff * inv_std

        self._xhat = xhat
        self._inv_std = inv_std
        return self.gamma.data * xhat + self.beta.data

    def backward(self, dout: torch.Tensor) -> torch.Tensor:
        assert self._xhat is not None and self._inv_std is not None, (
            "backward() called before forward()"
        )
        c = dout.shape[-1]
        dout_2d = dout.reshape(-1, c)
        xhat_2d = self._xhat.reshape(-1, c)

        self.gamma.grad += (dout_2d * xhat_2d).sum(dim=0)
        self.beta.grad += dout_2d.sum(dim=0)

        dxhat = dout * self.gamma.data
        dx = (self._inv_std / c) * (
            c * dxhat
            - dxhat.sum(dim=-1, keepdim=True)
            - self._xhat * (dxhat * self._xhat).sum(dim=-1, keepdim=True)
        )
        return dx

