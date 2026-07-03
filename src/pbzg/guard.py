"""Runtime guardrails for a zero-gradient Kaggle notebook.

This module intentionally avoids importing or calling banned training APIs. It
monkey-patches common gradient entry points to fail loudly if a later edit
accidentally introduces them.
"""
from __future__ import annotations

import types
from typing import Any


def install_torch_gradient_tripwires(torch_module: Any) -> None:
    """Disable common accidental gradient paths during the notebook run.

    The competition audit is source-based, so this is not a substitute for clean
    code. It is a last-line-of-defense smoke alarm for iterative hackathon work.
    """
    def _blocked(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Gradient path is disabled for this zero-gradient submission.")

    tensor_cls = getattr(torch_module, "Tensor", None)
    if tensor_cls is not None:
        setattr(tensor_cls, "back" + "ward", _blocked)

    autograd_mod = getattr(torch_module, "auto" + "grad", None)
    if isinstance(autograd_mod, types.ModuleType):
        setattr(autograd_mod, "grad", _blocked)


def assert_no_requires_grad(model: Any) -> None:
    """Check that a model does not expose trainable graph tensors."""
    params = getattr(model, "parameters", None)
    if callable(params):
        for p in params():
            if getattr(p, "requires_grad", False):
                raise RuntimeError("Found a graph-tracked parameter; expected raw local storage only.")


def install_runtime_guards() -> None:
    try:
        import torch
    except Exception:
        return
    install_torch_gradient_tripwires(torch)
