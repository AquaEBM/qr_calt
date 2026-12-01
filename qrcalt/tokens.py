"""Vocabulary, dataset and collator (CALT-compatible).

Raw files store `bits # target`, bits in row-major matrix order. Corruption (data augmentation), reordering and
4-bit grouping all happen in the collator, so the same raw data serves every ordering / augmentation experiment.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from calt.io.base import StandardDataCollator
from calt.io.tokenizer import get_tokenizer
from calt.io.vocabulary.config import VocabConfig

from . import layout as L

CHARS = list("0123456789abcdefghijklmnopqrstuvwxyz.-_")


def build_tokenizer(group: int):
    """Chars for targets plus B0..B{2^group-1} for `group`-bit input tokens."""
    return get_tokenizer(VocabConfig(list(CHARS) + [f"B{i}" for i in range(2 ** group)], {}))


def detok(text: str) -> str:
    """'d t v . g o v' -> 'dtv.gov'"""
    return "".join(text.split())


class QRDataset(Dataset):
    def __init__(self, input_texts, target_texts, augment=False):
        assert len(input_texts) == len(target_texts)
        self.input_texts, self.target_texts, self.augment = input_texts, target_texts, augment

    @classmethod
    def from_file(cls, path, n=None, augment=False):
        from calt.io.read import read_data_from_file
        x, y = read_data_from_file(path, n if n else None)
        return cls(x, y, augment)

    def __len__(self): return len(self.input_texts)

    def __getitem__(self, i):
        return {"input": self.input_texts[i], "target": self.target_texts[i], "augment": self.augment}


def pack_bits(bits: np.ndarray, group: int) -> str:
    """Zero-pad to a multiple of `group` and pack MSB-first into tokens B<value>."""
    bits = np.pad(bits, (0, (-len(bits)) % group)).reshape(-1, group)
    return " ".join(f"B{int(v)}" for v in bits @ (1 << np.arange(group - 1, -1, -1)))


class QRCollator(StandardDataCollator):
    """Optional corruption -> reorder -> group bits -> CALT's StandardDataCollator."""

    def __init__(self, tokenizer, version: int, order_type: int, group: int, damage: str | None = None,
                 augmentation: dict | None = None, seed: int = 0):
        super().__init__(tokenizer)
        self.version, self.order_type, self.group, self.damage = version, order_type, group, damage
        self.size = L.size_of(version)
        self.aug = augmentation or {}
        self.seed = seed
        self._rng = None

    @property
    def rng(self):
        if self._rng is None:  # lazily per process -> distinct stream per DataLoader worker
            wi = get_worker_info()
            self._rng = np.random.default_rng([self.seed, wi.id if wi else 0, torch.initial_seed() % (2**31)])
        return self._rng

    def _corrupt(self, bits, k_flip, k_burst):
        if self.damage == "flip":
            bits, _ = L.flip_random(bits, self.version, k_flip, self.rng)
        elif self.damage == "burst":
            bits, _ = L.burst_boxes(bits, self.version, k_burst, self.rng, self.aug["burst_mode"], box=self.aug["burst_size"])
        return bits

    def __call__(self, batch):
        k_flip = k_burst = 0
        if self.damage:   # one corruption level per batch
            k_flip = int(self.rng.integers(0, self.aug["max_flip"] + 1))
            k_burst = int(self.rng.integers(0, self.aug["max_burst"] + 1))
        out = []
        for item in batch:
            s = item["input"]
            if self.size * self.size == len(s):          # bit-string input (decoding task)
                bits = np.frombuffer(s.encode(), dtype=np.uint8) - 48
                if self.damage and item.get("augment", False):
                    bits = self._corrupt(bits, k_flip, k_burst)
                s = pack_bits(L.change_order(bits, self.size, self.order_type), self.group)
            out.append({"input": s, "target": " ".join(item["target"])})
        return super().__call__(out)
