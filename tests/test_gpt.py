"""PyTorch parity tests for the full manual GPT Transformer (`nanogpt.model`)."""

from collections.abc import Iterator
import torch

from nanogpt.model import GPT
from nanogpt.nn import Parameter
from nanogpt.reference_gpt import ReferenceGPT
from nanogpt.utils import cmp_grad, set_seed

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


def _build_matched_models(
    vocab_size: int = 16,
    n_embd: int = 16,
    block_size: int = 8,
    n_head: int = 4,
    n_layer: int = 2,
) -> tuple[ReferenceGPT, GPT]:
    ref = ReferenceGPT(
        vocab_size=vocab_size,
        n_embd=n_embd,
        block_size=block_size,
        n_head=n_head,
        n_layer=n_layer,
        dropout=0.0,
    ).double()
    manual = GPT(
        vocab_size=vocab_size,
        n_embd=n_embd,
        block_size=block_size,
        n_head=n_head,
        n_layer=n_layer,
        dropout=0.0,
    ).to(dtype=torch.float64)

    with torch.no_grad():
        for _, mp, rp, transpose in _iter_param_pairs(ref, manual):
            mp.data.copy_(rp.data.T if transpose else rp.data)
    return ref, manual


def _check_forward_and_backward(seq_len: int) -> None:
    vocab_size = 16
    ref, manual = _build_matched_models(vocab_size=vocab_size)
    idx = torch.randint(0, vocab_size, (2, seq_len))
    targets = torch.randint(0, vocab_size, (2, seq_len))

    ref_logits, ref_loss = ref(idx, targets)
    assert ref_loss is not None
    ref_loss.backward()

    manual_logits, manual_loss = manual(idx, targets)
    assert manual_loss is not None
    manual.backward()

    assert torch.allclose(manual_logits.reshape(-1, vocab_size), ref_logits, rtol=RTOL, atol=ATOL)
    assert torch.allclose(manual_loss, ref_loss, rtol=RTOL, atol=ATOL)

    for name, mp, rp, transpose in _iter_param_pairs(ref, manual):
        assert rp.grad is not None
        ref_grad = rp.grad.T if transpose else rp.grad
        assert cmp_grad(name, mp.grad, ref_grad, RTOL, ATOL, False)


def test_gpt_forward_and_backward_full_context() -> None:
    set_seed(101)
    _check_forward_and_backward(seq_len=8)


def test_gpt_forward_and_backward_short_context() -> None:
    set_seed(102)
    _check_forward_and_backward(seq_len=5)


def test_gpt_generate_shape_and_range() -> None:
    set_seed(103)
    vocab_size = 16
    _, manual = _build_matched_models(vocab_size=vocab_size)
    manual.train()
    idx = torch.randint(0, vocab_size, (2, 4))

    out = manual.generate(idx, max_new_tokens=10)

    assert out.shape == (2, 14)
    assert out.dtype == torch.long
    assert (out >= 0).all() and (out < vocab_size).all()
    assert manual.training is True


def test_gpt_save_and_load_roundtrip(tmp_path) -> None:
    set_seed(104)
    vocab_size = 16
    chars = list("abcdefghijklmnop")
    _, manual = _build_matched_models(vocab_size=vocab_size)
    manual.eval()

    ckpt_path = tmp_path / "mini_gpt.pt"
    manual.save(ckpt_path, chars=chars)

    loaded, loaded_chars = GPT.load(ckpt_path, device="cpu")
    loaded = loaded.to(dtype=torch.float64)
    loaded.eval()

    idx = torch.randint(0, vocab_size, (2, 6))
    orig_logits, _ = manual(idx)
    loaded_logits, _ = loaded(idx)

    assert loaded_chars == chars
    assert torch.equal(orig_logits, loaded_logits)


def test_gpt_generate_temperature_and_top_k() -> None:
    set_seed(105)
    vocab_size = 16
    _, manual = _build_matched_models(vocab_size=vocab_size)
    idx = torch.randint(0, vocab_size, (2, 4))

    out = manual.generate(idx, max_new_tokens=8, temperature=0.8, top_k=5)
    assert out.shape == (2, 12)
    assert (out >= 0).all() and (out < vocab_size).all()

    set_seed(1)
    greedy_a = manual.generate(idx, max_new_tokens=8, temperature=0.5, top_k=1)
    set_seed(999)
    greedy_b = manual.generate(idx, max_new_tokens=8, temperature=0.5, top_k=1)
    assert torch.equal(greedy_a, greedy_b)
