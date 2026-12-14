"""QR geometry for versions 1-40 (derived from the standard's tables in `segno`, verified against segno in tests), reading orders
and bit-level corruption primitives.

"Encoding region" = every module except finder(+separator), timing and alignment patterns: data + ECC codewords, remainder bits,
format bits, version-info bits (v>=7) and the dark module.  Corruption is applied inside (a part of) this region.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from segno import consts

EC_CODE = consts.ERROR_MAPPING          # {'L': 1, 'M': 0, 'Q': 3, 'H': 2}
REGIONS = ("encoding", "dc", "ecc", "codewords", "format", "remainder", "version_info")


def size_of(version: int) -> int:
    return 17 + 4 * version


def codewords(version: int, ec: str) -> tuple[int, int]:
    """(total codewords, data codewords)."""
    blocks = consts.ECC[version][EC_CODE[ec]]
    return sum(b.num_blocks * b.num_total for b in blocks), sum(b.num_blocks * b.num_data for b in blocks)


def capacity(version: int, ec: str) -> int:
    """Maximum number of characters (bytes) of a byte-mode symbol."""
    return (codewords(version, ec)[1] * 8 - 4 - (8 if version <= 9 else 16)) // 8


@lru_cache(maxsize=None)
def layout(version: int) -> dict:
    n = size_of(version)
    fn = np.zeros((n, n), bool)                                    # finder + separator, timing, alignment
    for r0, c0 in ((0, 0), (0, n - 8), (n - 8, 0)):
        fn[r0:r0 + 8, c0:c0 + 8] = True
    fn[6, :] = True
    fn[:, 6] = True
    if version >= 2:
        pos = consts.ALIGNMENT_POS[version - 2]
        for r in pos:
            for c in pos:
                if (r, c) in ((pos[0], pos[0]), (pos[0], pos[-1]), (pos[-1], pos[0])):
                    continue                                       # overlaps a finder pattern
                fn[r - 2:r + 3, c - 2:c + 3] = True
    fmt = np.zeros((n, n), bool)
    for c in (0, 1, 2, 3, 4, 5, 7, 8): fmt[8, c] = True
    for r in (0, 1, 2, 3, 4, 5, 7): fmt[r, 8] = True
    for c in range(n - 8, n): fmt[8, c] = True
    for r in range(n - 7, n): fmt[r, 8] = True
    dark = np.zeros((n, n), bool); dark[n - 8, 8] = True
    vinfo = np.zeros((n, n), bool)
    if version >= 7:
        vinfo[0:6, n - 11:n - 8] = True
        vinfo[n - 11:n - 8, 0:6] = True
    data = ~(fn | fmt | dark | vinfo)
    return {"fn": fn, "format": fmt, "dark": dark, "version_info": vinfo, "data": data, "region": ~fn}


@lru_cache(maxsize=None)
def zigzag(version: int) -> tuple:
    """Codeword placement order: ((r, c), ...) over the data modules (data + ECC codewords + remainder bits)."""
    n, d = size_of(version), layout(version)["data"]
    order, col, upward = [], n - 1, True
    while col > 0:
        if col == 6:
            col -= 1
        for r in (range(n - 1, -1, -1) if upward else range(n)):
            for dc in (0, -1):
                if d[r, col + dc]:
                    order.append((r, col + dc))
        upward, col = not upward, col - 2
    return tuple(order)


@lru_cache(maxsize=None)
def region_indices(version: int, ec: str, name: str) -> np.ndarray:
    """Flat (row-major) module indices of a named region."""
    n, L = size_of(version), layout(version)
    total, data = codewords(version, ec)
    zz = zigzag(version)
    assert len(zz) >= total * 8, (len(zz), total)
    flat = lambda rc: np.array([r * n + c for r, c in rc], dtype=np.int64)
    if name == "encoding": return np.flatnonzero(L["region"].ravel())
    if name == "dc": return flat(zz[: data * 8])
    if name == "ecc": return flat(zz[data * 8: total * 8])
    if name == "codewords": return flat(zz[: total * 8])
    if name == "remainder": return flat(zz[total * 8:])
    if name in ("format", "version_info"): return np.flatnonzero(L[name].ravel())
    raise ValueError(f"unknown region '{name}' (choose from {REGIONS})")


# ---------------------------------------------------------------- orderings
def change_order(bits: np.ndarray, size: int, order_type: int) -> np.ndarray:
    """Re-linearise a flat row-major array (8 reading orders)."""
    m = bits.reshape(size, size)
    outs = [m, m.T, m[:, ::-1], m[:, ::-1].T, m[::-1, :], m[::-1, :].T, m[::-1, ::-1], m[::-1, ::-1].T]
    if not 0 <= order_type <= 7: raise ValueError("order_type must be 0-7")
    return outs[order_type].ravel()


@lru_cache(maxsize=None)
def reading_permutation(size: int, order_type: int) -> np.ndarray:
    return change_order(np.arange(size * size), size, order_type)


# --------------------------------------------------------------- corruption
def flip_bits(bits: np.ndarray, pool: np.ndarray, k: int, rng) -> np.ndarray:
    """Flip k distinct bits drawn from `pool` (flat indices); k is capped at the pool size."""
    out = bits.copy()
    k = min(k, len(pool))
    if k > 0:
        out[rng.choice(pool, size=k, replace=False)] ^= 1
    return out


def burst_boxes(bits: np.ndarray, version: int, ec: str, n: int, rng, size=(3, 3), mode="force1", region="encoding",
                overlap=False, tries=200) -> tuple[np.ndarray, int]:
    """Corrupt n boxes (h, w) lying fully inside `region`. Returns (bits, number of boxes that could not be placed)."""
    s, (h, w) = size_of(version), size
    free = np.zeros(s * s, bool); free[region_indices(version, ec, region)] = True; free = free.reshape(s, s)
    taken = np.zeros_like(free)
    out, unplaced = bits.copy().reshape(s, s), 0
    for _ in range(n):
        for _ in range(tries):
            r, c = int(rng.integers(0, s - h + 1)), int(rng.integers(0, s - w + 1))
            sl = (slice(r, r + h), slice(c, c + w))
            if free[sl].all() and (overlap or not taken[sl].any()):
                taken[sl] = True
                if mode == "force1": out[sl] = 1
                elif mode == "force0": out[sl] = 0
                else: out[sl] ^= 1
                break
        else:
            unplaced += 1
    return out.ravel(), unplaced
