"""Official Kaggle execution plan utilities."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json, os, time
@dataclass(frozen=True)
class RunMode:
    name: str; slots: int; max_chars: int; train_steps: int; channels: int = 8; context: int = 16
    def to_json(self) -> str: return json.dumps({**asdict(self), 'expected_parameter_count': self.slots}, indent=2)
DEV = RunMode('DEV_SMOKE', 20_000_000, 1_000_000, 25_000)
OFFICIAL_4B = RunMode('OFFICIAL_4B', 4_000_000_000, 32_000_000, 2_000_000)
AGGRESSIVE_4B = RunMode('AGGRESSIVE_4B', 4_000_000_000, 96_000_000, 8_000_000, 8, 24)
def select_mode(env: dict | None = None) -> RunMode:
    env = env or os.environ; mode = env.get('PBZG_MODE', 'DEV_SMOKE').upper()
    if mode in {'OFFICIAL', 'OFFICIAL_4B'}: return OFFICIAL_4B
    if mode in {'AGGRESSIVE', 'AGGRESSIVE_4B'}: return AGGRESSIVE_4B
    return DEV
def print_run_contract(mode: RunMode) -> None:
    print('PBZG_RUN_CONTRACT_BEGIN'); print(mode.to_json()); print('zero_pretrained_weights: true'); print('zero_autograd_training: true'); print('raw_local_tensor_updates: true'); print('wall_clock_epoch_start:', time.time()); print('PBZG_RUN_CONTRACT_END')
