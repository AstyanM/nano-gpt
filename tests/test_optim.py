"""End-to-end training parity tests for manual `SGD` and `AdamW` optimizers."""

from collections.abc import Iterator
import torch

from nanogpt.model import GPT
from nanogpt.nn import Parameter
from nanogpt.optim import AdamW, SGD
from nanogpt.reference_gpt import ReferenceGPT
from nanogpt.utils import set_seed

RTOL = 1e-8
ATOL = 1e-10


def _iter_param_pairs(
    ref: ReferenceGPT,
    manual: GPT,
) -> Iterator[tuple[str, Parameter, torch.nn.Parameter, bool]]:
    yield ("tok_emb", manual.token_embedding_table.weight, ref.token_embedding_table.weight, False)
    yield ("pos_emb", manual.position_embedding_table.weight, ref.position_embedding_table.weight, False)

    for i, (rb, mb) in enumerate(zip(ref.blocks, manual.blocks)):
        yield (f"b{i}.ln1.g", mb.ln1.gamma, rb.ln1.weight, False)
        yield (f"b{i}.ln1.b", mb.ln1.beta, rb.ln1.bias, False)
        yield (f"b{i}.ln2.g", mb.ln2.gamma, rb.ln2.weight, False)
        yield (f"b{i}.ln2.b", mb.ln2.beta, rb.ln2.bias, False)
        for j, (rh, mh) in enumerate(zip(rb.sa.heads, mb.sa.heads)):
            yield (f"b{i}.h{j}.k", mh.key.weight, rh.key.weight, True)
            yield (f"b{i}.h{j}.q", mh.query.weight, rh.query.weight, True)
            yield (f"b{i}.h{j}.v", mh.value.weight, rh.value.weight, True)
        yield (f"b{i}.proj.w", mb.sa.proj.weight, rb.sa.proj.weight, True)
        yield (f"b{i}.proj.b", mb.sa.proj.bias, rb.sa.proj.bias, False)
        yield (f"b{i}.ff0.w", mb.ffwd.net[0].weight, rb.ffwd.net[0].weight, True)
        yield (f"b{i}.ff0.b", mb.ffwd.net[0].bias, rb.ffwd.net[0].bias, False)
        yield (f"b{i}.ff2.w", mb.ffwd.net[2].weight, rb.ffwd.net[2].weight, True)
        yield (f"b{i}.ff2.b", mb.ffwd.net[2].bias, rb.ffwd.net[2].bias, False)

    yield ("ln_f.g", manual.ln_f.gamma, ref.ln_f.weight, False)
    yield ("ln_f.b", manual.ln_f.beta, ref.ln_f.bias, False)
    yield ("lm_head.w", manual.lm_head.weight, ref.lm_head.weight, True)
    yield ("lm_head.b", manual.lm_head.bias, ref.lm_head.bias, False)


def _build_matched_models(vocab_size: int = 16) -> tuple[ReferenceGPT, GPT]:
    ref = ReferenceGPT(
        vocab_size=vocab_size,
        n_embd=16,
        block_size=8,
        n_head=4,
        n_layer=1,
        dropout=0.0,
    ).double()
    manual = GPT(
        vocab_size=vocab_size,
        n_embd=16,
        block_size=8,
        n_head=4,
        n_layer=1,
        dropout=0.0,
    ).to(dtype=torch.float64)

    with torch.no_grad():
        for _, mp, rp, transpose in _iter_param_pairs(ref, manual):
            mp.data.copy_(rp.data.T if transpose else rp.data)
    return ref, manual


def _run_parity_loop(
    ref: ReferenceGPT,
    manual: GPT,
    ref_opt: torch.optim.Optimizer,
    manual_opt: SGD | AdamW,
    steps: int,
    vocab_size: int = 16,
) -> None:
    for _ in range(steps):
        idx = torch.randint(0, vocab_size, (2, 8))
        targets = torch.randint(0, vocab_size, (2, 8))

        ref_opt.zero_grad()
        _, ref_loss = ref(idx, targets)
        assert ref_loss is not None
        ref_loss.backward()
        ref_opt.step()

        manual_opt.zero_grad()
        _, manual_loss = manual(idx, targets)
        assert manual_loss is not None
        manual.backward()
        manual_opt.step()

        assert torch.allclose(manual_loss, ref_loss, rtol=RTOL, atol=ATOL)

    for _, mp, rp, transpose in _iter_param_pairs(ref, manual):
        expected = rp.data.T if transpose else rp.data
        assert torch.allclose(mp.data, expected, rtol=RTOL, atol=ATOL)


def test_sgd_matches_pytorch() -> None:
    set_seed(201)
    ref, manual = _build_matched_models()
    ref_opt = torch.optim.SGD(ref.parameters(), lr=1e-2)
    manual_opt = SGD(manual.parameters(), lr=1e-2)
    _run_parity_loop(ref, manual, ref_opt, manual_opt, steps=5)


def test_adamw_matches_pytorch() -> None:
    set_seed(202)
    ref, manual = _build_matched_models()
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-3, weight_decay=0.01)
    manual_opt = AdamW(manual.parameters(), lr=1e-3, weight_decay=0.01)
    _run_parity_loop(ref, manual, ref_opt, manual_opt, steps=10)
