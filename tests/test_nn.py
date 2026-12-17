"""PyTorch parity tests for manual tensor-level layers in `nanogpt.nn`."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanogpt.nn import CrossEntropyLoss, Embedding, LayerNorm, Linear, ReLU, Tanh
from nanogpt.utils import cmp_grad, set_seed

RTOL = 1e-8
ATOL = 1e-10


def test_linear_2d_and_3d() -> None:
    set_seed(42)
    for shape in ((4, 8), (2, 3, 8)):
        ref = nn.Linear(8, 5).double()
        manual = Linear(8, 5).to(dtype=torch.float64)
        with torch.no_grad():
            manual.weight.data.copy_(ref.weight.data.T)
            manual.bias.data.copy_(ref.bias.data)

        x_data = torch.randn(shape, dtype=torch.float64)
        x_ref = x_data.clone().requires_grad_(True)
        dout = torch.randn(*shape[:-1], 5, dtype=torch.float64)

        ref_out = ref(x_ref)
        (ref_out * dout).sum().backward()

        manual_out = manual(x_data)
        dx = manual.backward(dout)

        assert torch.allclose(manual_out, ref_out, rtol=RTOL, atol=ATOL)
        assert cmp_grad(f"linear_dx_{len(shape)}d", dx, x_ref.grad, RTOL, ATOL, False)
        assert cmp_grad("linear_w", manual.weight.grad, ref.weight.grad.T, RTOL, ATOL, False)
        assert cmp_grad("linear_b", manual.bias.grad, ref.bias.grad, RTOL, ATOL, False)


def test_embedding() -> None:
    set_seed(43)
    ref = nn.Embedding(10, 6).double()
    manual = Embedding(10, 6).to(dtype=torch.float64)
    with torch.no_grad():
        manual.weight.data.copy_(ref.weight.data)

    idx = torch.tensor([[0, 2, 0, 5, 2], [9, 1, 9, 4, 1], [3, 3, 7, 8, 0]])
    dout = torch.randn(3, 5, 6, dtype=torch.float64)

    ref_out = ref(idx)
    (ref_out * dout).sum().backward()

    manual_out = manual(idx)
    assert manual.backward(dout) is None

    assert torch.allclose(manual_out, ref_out, rtol=RTOL, atol=ATOL)
    assert cmp_grad("embedding_w", manual.weight.grad, ref.weight.grad, RTOL, ATOL, False)


def test_relu_and_tanh() -> None:
    set_seed(44)
    x_data = torch.randn(2, 4, 6, dtype=torch.float64)
    x_data = torch.where(x_data == 0, 0.5, x_data)
    dout = torch.randn(2, 4, 6, dtype=torch.float64)

    for manual_fn, ref_fn in ((ReLU(), F.relu), (Tanh(), torch.tanh)):
        x_ref = x_data.clone().requires_grad_(True)
        ref_out = ref_fn(x_ref)
        (ref_out * dout).sum().backward()

        manual_out = manual_fn(x_data)
        dx = manual_fn.backward(dout)

        assert torch.allclose(manual_out, ref_out, rtol=RTOL, atol=ATOL)
        assert cmp_grad("act_dx", dx, x_ref.grad, RTOL, ATOL, False)


def test_layernorm_3d() -> None:
    set_seed(45)
    ref = nn.LayerNorm(12).double()
    with torch.no_grad():
        ref.weight.copy_(torch.randn(12, dtype=torch.float64))
        ref.bias.copy_(torch.randn(12, dtype=torch.float64))

    manual = LayerNorm(12).to(dtype=torch.float64)
    with torch.no_grad():
        manual.gamma.data.copy_(ref.weight.data)
        manual.beta.data.copy_(ref.bias.data)

    x_data = torch.randn(2, 4, 12, dtype=torch.float64)
    x_ref = x_data.clone().requires_grad_(True)
    dout = torch.randn(2, 4, 12, dtype=torch.float64)

    ref_out = ref(x_ref)
    (ref_out * dout).sum().backward()

    manual_out = manual(x_data)
    dx = manual.backward(dout)

    assert torch.allclose(manual_out, ref_out, rtol=RTOL, atol=ATOL)
    assert cmp_grad("ln_dx", dx, x_ref.grad, RTOL, ATOL, False)
    assert cmp_grad("ln_gamma", manual.gamma.grad, ref.weight.grad, RTOL, ATOL, False)
    assert cmp_grad("ln_beta", manual.beta.grad, ref.bias.grad, RTOL, ATOL, False)


def test_cross_entropy_loss_3d() -> None:
    set_seed(46)
    logits_data = torch.randn(2, 4, 11, dtype=torch.float64)
    logits_ref = logits_data.clone().requires_grad_(True)
    targets = torch.randint(0, 11, (2, 4))

    ref_loss = F.cross_entropy(logits_ref.reshape(-1, 11), targets.reshape(-1))
    ref_loss.backward()

    loss_fn = CrossEntropyLoss()
    manual_loss = loss_fn(logits_data, targets)
    dlogits = loss_fn.backward()

    assert torch.allclose(manual_loss, ref_loss, rtol=RTOL, atol=ATOL)
    assert cmp_grad("ce_dlogits", dlogits, logits_ref.grad, RTOL, ATOL, False)
