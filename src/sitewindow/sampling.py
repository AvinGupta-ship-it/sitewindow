"""Arithmetic of the posterior samplers.

PyTensor compiles a model with floating-point reassociation allowed. The order of a sum then
depends on whether a routine was compiled in this process or loaded from the compile cache, the log
density changes in its last digits, and a Hamiltonian trajectory amplifies that to different draws
under one seed. Strict arithmetic makes the draws a function of the model, the data and the seed."""

from __future__ import annotations


def strict_arithmetic() -> None:
    """Compile every later PyTensor function without reassociation."""
    import pytensor

    if hasattr(pytensor.config, "numba__fastmath"):
        pytensor.config.numba__fastmath = False


__all__ = ["strict_arithmetic"]
