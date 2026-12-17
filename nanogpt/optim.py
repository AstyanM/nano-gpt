"""Manual optimizers (SGD and AdamW) operating under torch.no_grad()."""

from __future__ import annotations

import torch

from .nn import Parameter


class SGD:
    """Stochastic Gradient Descent optimizer without torch.optim."""

    def __init__(self, parameters: list[Parameter], lr: float = 1e-3) -> None:
        self.parameters = list(parameters)
        self.lr = lr

    def zero_grad(self) -> None:
        for param in self.parameters:
            param.zero_grad()

    def step(self) -> None:
        with torch.no_grad():
            for param in self.parameters:
                param.data -= self.lr * param.grad


class AdamW:
    """AdamW optimizer with decoupled weight decay, without torch.optim."""

    def __init__(
        self,
        parameters: list[Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.parameters = list(parameters)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay

        self.m = [torch.zeros_like(p.data) for p in self.parameters]
        self.v = [torch.zeros_like(p.data) for p in self.parameters]
        self.t = 0

    def zero_grad(self) -> None:
        for param in self.parameters:
            param.zero_grad()

    def step(self) -> None:
        with torch.no_grad():
            self.t += 1
            b1_corr = 1.0 - self.beta1**self.t
            b2_corr = 1.0 - self.beta2**self.t

            for i, param in enumerate(self.parameters):
                g = param.grad
                if self.weight_decay != 0.0:
                    param.data -= self.lr * self.weight_decay * param.data

                self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
                self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)

                m_hat = self.m[i] / b1_corr
                v_hat = self.v[i] / b2_corr
                param.data -= self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)
