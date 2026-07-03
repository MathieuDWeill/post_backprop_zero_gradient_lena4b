"""Ablation helpers for local-rule variants."""
from __future__ import annotations
from dataclasses import dataclass
@dataclass(frozen=True)
class LocalRuleVariant:
    name: str; local_step: int; context: int; channels: int; decay_period: int; negative_stride: int
VARIANTS = [LocalRuleVariant('lena_base',2,16,8,4096,9973), LocalRuleVariant('lena_context24',2,24,8,4096,10007), LocalRuleVariant('lena_fast_step3',3,16,8,2048,9967), LocalRuleVariant('lena_stable_decay',1,24,12,1024,10009)]
def variant_table_markdown() -> str:
    lines=['| variant | step | context | channels | decay | negative stride |','|---|---:|---:|---:|---:|---:|']
    for v in VARIANTS: lines.append(f'| {v.name} | {v.local_step} | {v.context} | {v.channels} | {v.decay_period} | {v.negative_stride} |')
    return '\n'.join(lines)
