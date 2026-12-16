"""
This file is dedicated to utility functions that will serve the global framework.


"""

import numpy as np
import torch
import torch.nn.functional as F


def make_encode(seq_symb: list[str], start_symb: str, end_symb: str = None):

    assert start_symb not in set(seq_symb)
    if end_symb:
        assert end_symb not in set(seq_symb)

    offset = 2 if end_symb else 1
    vocab_size = len(set(seq_symb)) + offset

    stoi = {s: i + offset for i, s in enumerate(seq_symb)}
    stoi[start_symb] = 0
    if end_symb:
        stoi[end_symb] = 1
    else :
        end_symb = start_symb

    itos = {i: s for s, i in stoi.items()}

    def encode_seq(seq: list[str]):
        seq = [start_symb] + list(seq) + [end_symb]
        return F.one_hot(torch.tensor([stoi[c] for c in seq]), vocab_size)

    def decode_seq(seqs: torch.Tensor):
        ret_shape = seqs.shape

        # indice du 1 dans chaque vecteur one-hot
        idx = seqs.reshape(-1, vocab_size).argmax(dim=-1)
        dec_flat = [itos[int(i)] for i in idx]

        out_shape = tuple(ret_shape[:-1])
        if out_shape == ():
            return dec_flat[0]
        return np.array(dec_flat, dtype=object).reshape(out_shape)

    return itos, stoi, encode_seq, decode_seq