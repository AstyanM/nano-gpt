"""Utility helpers for device selection, reproducibility, and gradient checks."""

from __future__ import annotations

import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Return the preferred torch device or auto-detect CUDA / MPS / CPU."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Set PyTorch RNG seed for CPU and all CUDA devices if available."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cmp_grad(
    name: str,
    manual_grad: torch.Tensor,
    ref_grad: torch.Tensor,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    verbose: bool = True,
) -> bool:
    """Compare a manual gradient tensor against a reference gradient tensor."""
    manual = manual_grad.detach()
    ref = ref_grad.detach().to(device=manual.device, dtype=manual.dtype)

    exact = torch.equal(manual, ref)
    approx = torch.allclose(manual, ref, rtol=rtol, atol=atol)
    maxdiff = (manual - ref).abs().max().item() if manual.numel() > 0 else 0.0

    if verbose:
        print(
            f"{name:15s} | exact: {str(exact):5s} | "
            f"approximate: {str(approx):5s} | maxdiff: {maxdiff}"
        )
    return approx
