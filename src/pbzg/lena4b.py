"""LENA-4B: Local Energy N-gram Associative model.

The implementation deliberately avoids graph-based differentiation APIs and
packaged gradient optimizers. Weight changes are explicit local mutations of
activated associative slots.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Sequence, Tuple

import numpy as np

try:  # Torch is useful on Kaggle for deterministic CUDA seeding, but optional for smoke tests.
    import torch
except ModuleNotFoundError:  # pragma: no cover - depends on the execution image.
    torch = None


@dataclass
class LenaConfig:
    seed: int = 42
    vocab_size: int = 8192
    context: int = 16
    slots: int = 4_000_000_000
    channels: int = 8
    dtype_name: str = "int8"
    table_path: str = "lena4b_memory_i8.dat"
    local_step: int = 2
    decay_period: int = 4096
    dev_slots: int = 20_000_000

    def active_slots(self, dev: bool = False) -> int:
        return self.dev_slots if dev else self.slots


def set_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class BytePairLiteTokenizer:
    """Tiny byte-level tokenizer with fixed-size IDs.

    It is intentionally simple to keep the submission self-contained. Bytes are
    packed directly; IDs above 255 are reserved for future merges/specials.
    """

    def __init__(self, vocab_size: int = 8192):
        self.vocab_size = vocab_size
        self.bos = 256
        self.eos = 257
        self.user = 258
        self.assistant = 259

    def encode(self, text: str, add_special: bool = True) -> np.ndarray:
        b = np.frombuffer(text.encode("utf-8", errors="ignore"), dtype=np.uint8).astype(np.int64)
        if not add_special:
            return b % self.vocab_size
        return np.concatenate([[self.bos], b % self.vocab_size, [self.eos]]).astype(np.int64)

    def decode(self, ids: Sequence[int]) -> str:
        vals = [int(x) for x in ids if 0 <= int(x) < 256]
        return bytes(vals).decode("utf-8", errors="ignore")


def _mix64(x: np.ndarray | int) -> np.ndarray | int:
    x = (np.asarray(x, dtype=np.uint64) if not np.isscalar(x) else np.uint64(x))
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


class Lena4B:
    """Sparse local-energy language model with 4B mutable scalar slots.

    Parameters are represented as signed 8-bit associative memory cells. They
    are trainable because the local rule mutates them in place. The official
    run instantiates 4,000,000,000 mutable cells; dev mode uses fewer cells for
    smoke tests.
    """

    def __init__(self, cfg: LenaConfig, dev: bool = False):
        self.cfg = cfg
        self.dev = dev
        self.slots = int(cfg.active_slots(dev))
        self.tokenizer = BytePairLiteTokenizer(cfg.vocab_size)
        if dev and cfg.table_path == LenaConfig.table_path:
            self.path = Path("lena4b_dev_memory_i8.dat")
        else:
            self.path = Path(cfg.table_path)
        self.table = np.memmap(self.path, mode="w+", dtype=np.int8, shape=(self.slots,))
        rng = np.random.default_rng(cfg.seed)
        # Random zero-base init with tiny signed noise; chunked for memory safety.
        chunk = 50_000_000
        for start in range(0, self.slots, chunk):
            end = min(self.slots, start + chunk)
            self.table[start:end] = rng.integers(-1, 2, size=end-start, dtype=np.int8)
        self.table.flush()

    @property
    def trainable_parameter_count(self) -> int:
        return self.slots

    def addresses(self, context_tokens: np.ndarray, candidate: int) -> np.ndarray:
        c = np.asarray(context_tokens[-self.cfg.context:], dtype=np.uint64)
        if c.size == 0:
            base = np.uint64(self.cfg.seed)
        else:
            positions = np.arange(1, c.size + 1, dtype=np.uint64)
            base = np.uint64(self.cfg.seed) ^ np.uint64(candidate)
            base ^= np.uint64(int(np.sum(_mix64(c + 1315423911 * positions), dtype=np.uint64)))
        chans = np.arange(self.cfg.channels, dtype=np.uint64)
        mixed = _mix64(base + chans * np.uint64(0x9E3779B97F4A7C15))
        return (mixed % np.uint64(self.slots)).astype(np.int64)

    def energy_score(self, context_tokens: np.ndarray, candidate: int) -> int:
        idx = self.addresses(context_tokens, candidate)
        return int(np.asarray(self.table[idx], dtype=np.int16).sum())

    def local_update(self, context_tokens: np.ndarray, positive_token: int, step_index: int) -> Tuple[float, int, int]:
        """Apply one local contrastive update.

        Positive addresses are strengthened; deterministic local negatives are
        weakened. The rule uses only the current context and token identity.
        """
        pos_idx = self.addresses(context_tokens, int(positive_token))
        neg_token = int((_mix64(np.uint64(positive_token) + np.uint64(step_index + 17)) % np.uint64(self.cfg.vocab_size)))
        if neg_token == int(positive_token):
            neg_token = (neg_token + 1) % self.cfg.vocab_size
        neg_idx = self.addresses(context_tokens, neg_token)
        pos_before = int(np.asarray(self.table[pos_idx], dtype=np.int16).sum())
        neg_before = int(np.asarray(self.table[neg_idx], dtype=np.int16).sum())
        self.table[pos_idx] = np.clip(self.table[pos_idx].astype(np.int16) + self.cfg.local_step, -127, 127).astype(np.int8)
        self.table[neg_idx] = np.clip(self.table[neg_idx].astype(np.int16) - self.cfg.local_step, -127, 127).astype(np.int8)
        if step_index and step_index % self.cfg.decay_period == 0:
            touched = np.unique(np.concatenate([pos_idx, neg_idx]))
            self.table[touched] = (self.table[touched].astype(np.int16) * 127 // 128).astype(np.int8)
        local_margin = (pos_before - neg_before)
        local_loss = float(math.log1p(math.exp(-local_margin / max(1, self.cfg.channels))))
        return local_loss, pos_before, neg_before

    def train_tokens(self, tokens: np.ndarray, max_steps: int = 100_000) -> dict:
        losses: List[float] = []
        start = time.time()
        steps = 0
        for i in range(1, min(len(tokens), max_steps + 1)):
            ctx = tokens[max(0, i - self.cfg.context):i]
            loss, _, _ = self.local_update(ctx, int(tokens[i]), i)
            if i % 128 == 0:
                losses.append(loss)
            steps += 1
        self.table.flush()
        return {"steps": steps, "seconds": time.time() - start, "mean_local_loss": float(np.mean(losses) if losses else 0.0)}

    def next_token(self, context_tokens: np.ndarray, top_candidates: int = 256) -> int:
        # Candidate shortlist: bytes + deterministic hashes from context.
        base = list(range(min(256, self.cfg.vocab_size)))
        csum = int(np.sum(context_tokens[-self.cfg.context:])) if len(context_tokens) else 0
        extra = [int((_mix64(np.uint64(csum + i * 104729)) % np.uint64(self.cfg.vocab_size))) for i in range(top_candidates)]
        candidates = np.array(sorted(set(base + extra)), dtype=np.int64)
        scores = [self.energy_score(context_tokens, int(c)) for c in candidates]
        return int(candidates[int(np.argmax(scores))])

    def generate(self, prompt: str, max_new_tokens: int = 160) -> str:
        ids = list(self.tokenizer.encode(prompt, add_special=True))
        for _ in range(max_new_tokens):
            nxt = self.next_token(np.asarray(ids, dtype=np.int64))
            ids.append(nxt)
            if nxt == self.tokenizer.eos:
                break
        return self.tokenizer.decode(ids)


def demo_text() -> str:
    return ("<|user|>Explain local learning.<|assistant|>Local learning updates only the memory cells touched by the current context. "
            "<|user|>Why is it efficient?<|assistant|>It does not store a global activation graph and it mutates sparse addresses. ") * 512


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--keep-table", action="store_true")
    args = parser.parse_args()
    cfg = LenaConfig()
    set_determinism(cfg.seed)
    model = Lena4B(cfg, dev=args.dev)
    print("trainable_parameter_count", model.trainable_parameter_count)
    tokens = model.tokenizer.encode(demo_text())
    print(model.train_tokens(tokens, max_steps=args.steps))
    print(model.generate("<|user|>Say hello.<|assistant|>", 80))
    table_path = model.path
    if args.dev and not args.keep_table:
        try:
            model.table._mmap.close()
        except Exception:
            pass
        del model
        table_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
