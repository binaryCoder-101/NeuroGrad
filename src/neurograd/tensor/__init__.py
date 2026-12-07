"""Tensor engine: NumPy-backed arrays with autograd.

Import it explicitly (``from neurograd.tensor import Tensor``). The top-level
``neurograd`` package doesn't import it, because it needs NumPy and the browser
playground runs the scalar engine without NumPy.
"""

from neurograd.tensor import functional
from neurograd.tensor.tensor import Tensor, is_grad_enabled, no_grad, unbroadcast

__all__ = ["Tensor", "functional", "is_grad_enabled", "no_grad", "unbroadcast"]
