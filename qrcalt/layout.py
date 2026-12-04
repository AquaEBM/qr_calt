"""QR layout geometry, reading orders, corruption functions and theory.

Everything here is derived from the QR standard (versions 1-6, no version-info
blocks) and is verified against `segno` in tests/test_layout.py.

"Encoding region" = every module except finder(+separator), timing and
alignment patterns.  It contains data + ECC codewords, the 2x15 format bits,
the remainder bits and the dark module (= N=598 for v3, 390 for v2, as in the
paper / old code).  Corruption is applied to this region only.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

# (total codewords, data codewords) per (version, EC level); remainder bits
CODEWORDS = {
    (1, "L"): (26, 19), (1, "M"): (26, 16), (1, "Q"): (26, 13), (1, "H"): (26, 9),
    (2, "L"): (44, 34), (2, "M"): (44, 28), (2, "Q"): (44, 22), (2, "H"): (44, 16),
    (3, "L"): (70, 55), (3, "M"): (70, 44), (3, "Q"): (70, 34), (3, "H"): (70, 26),
}
REMAINDER_BITS = {1: 0, 2: 7, 3: 7, 4: 7}


def size_of(version: int) -> int:
    return 17 + 4 * version

def input_length(version: int, group: int) -> int:
    """Encoder tokens for one code: ceil(size^2 / group) bits-tokens + <s> and </s>. Valid for versions 1-40."""
    return math.ceil(size_of(version) ** 2 / group) + 2

@lru_cache(maxsize=None)
def layout(version: int):
    """Return dict of boolean (size,size) masks: finder_timing_align, format, dark, data."""
    n = size_of(version)
    fn = np.zeros((n, n), bool)  # finder+separator, timing, alignment
    for r0, c0 in ((0, 0), (0, n - 8), (n - 8, 0)):
        fn[r0:r0 + 8, c0:c0 + 8] = True
    fn[6, :] = True
    fn[:, 6] = True
    if version >= 2:
        c = n - 7
        fn[c - 2:c + 3, c - 2:c + 3] = True
    fmt = np.zeros((n, n), bool)
    for c in (0, 1, 2, 3, 4, 5, 7, 8):
        fmt[8, c] = True
    for r in (0, 1, 2, 3, 4, 5, 7):
        fmt[r, 8] = True
    for c in range(n - 8, n):
        fmt[8, c] = True
    for r in range(n - 7, n):
        fmt[r, 8] = True
    dark = np.zeros((n, n), bool)
    dark[n - 8, 8] = True
    data = ~(fn | fmt | dark)
    return {"fn": fn, "format": fmt, "dark": dark, "data": data, "region": ~fn}


@lru_cache(maxsize=None)
def zigzag(version: int):
    """Codeword placement order: list of (r,c) over data modules (data+ECC+remainder)."""
    n = size_of(version)
    d = layout(version)["data"]
    order, col, upward = [], n - 1, True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if upward else range(n)
        for r in rows:
            for dc in (0, -1):
                if d[r, col + dc]:
                    order.append((r, col + dc))
        upward, col = not upward, col - 2
    return order


def split_regions(version: int, ec: str):
    """Flat (row-major) index arrays: dc, ecc, remainder, format, dark, region."""
    n = size_of(version)
    total, data = CODEWORDS[(version, ec)]
    zz = zigzag(version)
    assert len(zz) == total * 8 + REMAINDER_BITS[version], (len(zz), total)
    flat = lambda rc: np.array([r * n + c for r, c in rc], dtype=np.int64)
    L = layout(version)
    return {
        "dc": flat(zz[: data * 8]),
        "ecc": flat(zz[data * 8: total * 8]),
        "remainder": flat(zz[total * 8:]),
        "format": np.flatnonzero(L["format"].ravel()),
        "dark": np.flatnonzero(L["dark"].ravel()),
        "region": np.flatnonzero(L["region"].ravel()),
    }


# ---------------------------------------------------------------- orderings
def change_order(bits: np.ndarray, size: int, order_type: int) -> np.ndarray:
    """Re-linearise a flat row-major bit array. Same 8 orders as the old utils.change_order."""
    m = bits.reshape(size, size)
    if order_type == 0: out = m
    elif order_type == 1: out = m.T
    elif order_type == 2: out = m[:, ::-1]
    elif order_type == 3: out = m[:, ::-1].T
    elif order_type == 4: out = m[::-1, :]
    elif order_type == 5: out = m[::-1, :].T
    elif order_type == 6: out = m[::-1, ::-1]
    elif order_type == 7: out = m[::-1, ::-1].T
    else: raise ValueError("order_type must be 0-7")
    return out.ravel()


# --------------------------------------------------------------- corruption
def flip_random(bits: np.ndarray, version: int, k: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Flip k distinct random bits of the encoding region (row-major bits)."""
    idx = rng.choice(split_regions(version, "L")["region"], size=k, replace=False)
    out = bits.copy()
    out[idx] ^= 1
    return out, idx


def flip_in(bits: np.ndarray, pool: np.ndarray, k: int, rng):
    idx = rng.choice(pool, size=k, replace=False)
    out = bits.copy()
    out[idx] ^= 1
    return out, idx


def burst_boxes(bits: np.ndarray, version: int, n: int, rng, mode="force1", box=3, tries=200):
    """Corrupt n non-overlapping box x box squares lying fully in the encoding region."""
    s = size_of(version)
    free = layout(version)["region"].copy()
    taken = np.zeros_like(free)
    out = bits.copy().reshape(s, s)
    touched = []
    for _ in range(n):
        for _ in range(tries):
            r, c = rng.integers(0, s - box + 1, size=2)
            sl = (slice(r, r + box), slice(c, c + box))
            if free[sl].all() and not taken[sl].any():
                taken[sl] = True
                if mode == "force1": out[sl] = 1
                elif mode == "force0": out[sl] = 0
                elif mode == "flip": out[sl] ^= 1
                else: raise ValueError(mode)
                touched.append((r, c))
                break
        else:
            raise RuntimeError("could not place burst boxes")
    return out.ravel(), touched


# ------------------------------------------------------------------- theory
def _p_data(n, Nd, M, t):
    if n < 0 or n > Nd:
        return 0.0
    total = math.comb(Nd, n)
    num = 0
    for k in range(t + 1):
        ways = 0
        for j in range(k + 1):
            avail = (k - j) * 8
            if avail < n:
                continue
            ways += (-1) ** j * math.comb(k, j) * math.comb(avail, n)
        num += math.comb(M, k) * ways
    return num / total


def _p_format(q):
    if q < 0:
        return 0.0
    return sum(1 for i in range(q + 1) if i <= 3 or (q - i) <= 3) / (q + 1)


def theory_success(version: int, ec: str, n: int) -> float:
    """Theorem 4.1 of the paper: success rate of RS error correction under n uniform bit flips."""
    total_cw, data_cw = CODEWORDS[(version, ec)]
    M, Mecc = total_cw, total_cw - data_cw
    t = Mecc // 2
    Nd = 8 * M
    Nf = 30
    N = len(split_regions(version, ec)["region"])
    Nr = N - Nd - Nf
    tot = math.comb(N, n)
    s = 0.0
    for p in range(max(0, n - Nf - Nr), min(n, Nd) + 1):
        for q in range(max(0, n - p - Nr), min(n - p, Nf) + 1):
            w = math.comb(Nd, p) * math.comb(Nf, q) * math.comb(Nr, n - p - q)
            s += w * _p_data(p, Nd, M, t) * _p_format(q)
    return s / tot
