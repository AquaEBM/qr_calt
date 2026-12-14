"""QR rendering of target texts (segno) and input corruption. Runs in worker processes; everything is derived from per-sample seeds."""
from __future__ import annotations

import random

import numpy as np
import segno

from . import layout as L
from .config import derive


def choose_mask(spec, rng: random.Random):
    """None = penalty rule (segno chooses)."""
    m = spec["mask"]
    if m == "penalty": return None
    if m == "uniform": return rng.randrange(8)
    return rng.choices(m["values"], m["weights"])[0] if m["weights"] else rng.choice(m["values"])


def encode(text: str, version: int, ec: str, mask) -> tuple[np.ndarray, int]:
    q = segno.make(text, version=version, error=ec, mask=mask, mode="byte", micro=False, boost_error=False)
    assert q.version == version, (text, q.version)
    return np.array(q.matrix, dtype=np.uint8).ravel(), int(q.mask)


def corrupt_bits(bits: np.ndarray, version: int, ec: str, steps: list, rng) -> tuple[np.ndarray, int]:
    unplaced = 0
    for s in steps:
        k = int(rng.integers(s["count"][0], s["count"][1] + 1))
        if s["type"] == "flip":
            bits = L.flip_bits(bits, L.region_indices(version, ec, s["region"]), k, rng)
        else:
            bits, u = L.burst_boxes(bits, version, ec, k, rng, tuple(s["size"]), s["mode"], s["region"], s["overlap"]); unplaced += u
    return bits, unplaced


def render_batch(args):
    """(spec, texts, j0) -> (packed bits [n, bytes], masks [n], unplaced bursts).  spec carries the chunk's settings."""
    sp, texts, j0 = args
    version, ec = sp["version"], sp["ec"]
    out = np.zeros((len(texts), -(-L.size_of(version) ** 2 // 8)), np.uint8)
    masks, unplaced = np.zeros(len(texts), np.uint8), 0
    for i, t in enumerate(texts):
        j = j0 + i
        bits, m = encode(t, version, ec, choose_mask(sp["input"], random.Random(derive("mask", sp["seed"], sp["portion"], sp["ci"], j))))
        if sp["input_corruption"]:
            bits, u = corrupt_bits(bits, version, ec, sp["input_corruption"],
                                   np.random.default_rng(derive("ic", sp["seed"], sp["portion"], sp["ci"], j)))
            unplaced += u
        out[i], masks[i] = np.packbits(bits), m
    return out, masks, unplaced
