"""Memory accounting helpers for the LENA-4B submission.

These helpers are deliberately simple and transparent. They do not benchmark a
competitor baseline; they compute conservative lower-bound memory accounting
that can be printed in the notebook/writeup.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class MemoryEstimate:
    parameters: int
    lena_train_state_gb: float
    adamw_lower_bound_gb: float
    reduction_ratio: float
    notes: str


def estimate_memory(parameters: int = 4_000_000_000) -> MemoryEstimate:
    """Return a transparent lower-bound memory comparison.

    LENA uses one int8 mutable slot per parameter. AdamW lower bound assumes fp16
    parameters and gradients plus two fp32 moment buffers. This ignores activation
    graphs, CUDA allocator fragmentation, and framework overhead, so it is a
    favorable lower-bound for AdamW.
    """
    gb = 1024 ** 3
    lena = parameters * 1 / gb
    adamw = (parameters * 2 + parameters * 2 + parameters * 4 + parameters * 4) / gb
    reduction = 1.0 - (lena / adamw)
    return MemoryEstimate(
        parameters=parameters,
        lena_train_state_gb=lena,
        adamw_lower_bound_gb=adamw,
        reduction_ratio=reduction,
        notes="AdamW lower bound = fp16 params + fp16 grads + two fp32 moments; activations excluded.",
    )


def estimate_memory_dict(parameters: int = 4_000_000_000) -> dict:
    return asdict(estimate_memory(parameters))


if __name__ == "__main__":
    print(estimate_memory_dict())
