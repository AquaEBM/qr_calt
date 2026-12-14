"""Vectorised pre-tokenization of whole portions (no tokenization happens while training).

outputs/<exp>/tokenized/<portion>/  inputs.npy [N, L] ids incl. <s> </s> | targets.npy [N, T] ids incl. <s> </s> + tlens.npy (decode) | tok.json
"""
from __future__ import annotations

import json
from collections import namedtuple
from pathlib import Path

import numpy as np

from . import layout as L
from .config import digest

TokenIds = namedtuple("TokenIds", "b chars bos eos pad vocab_size")      # b: array value -> id of token B<value>; chars: {char: id}


def _dtype(ids: TokenIds): return np.uint8 if ids.vocab_size <= 256 else np.uint16


def tokenize_inputs(packed: np.ndarray, version: int, order: int, group: int, ids: TokenIds, block=5000) -> np.ndarray:
    n = L.size_of(version)
    perm = L.reading_permutation(n, order)
    pad = (-n * n) % group
    w = (1 << np.arange(group - 1, -1, -1)).astype(np.int64)
    out = np.empty((len(packed), (n * n + pad) // group + 2), _dtype(ids))
    out[:, 0], out[:, -1] = ids.bos, ids.eos
    for s in range(0, len(packed), block):
        bits = np.unpackbits(np.asarray(packed[s:s + block]), axis=1)[:, :n * n][:, perm]
        bits = np.pad(bits, ((0, 0), (0, pad))).reshape(len(bits), -1, group)
        out[s:s + block, 1:-1] = ids.b[bits @ w]
    return out


def tokenize_targets(texts: list[str], ids: TokenIds) -> tuple[np.ndarray, np.ndarray]:
    lens = np.array([len(t) + 2 for t in texts], np.int32)
    arr = np.full((len(texts), int(lens.max()) if len(texts) else 2), ids.pad, _dtype(ids))
    table = np.full(128, ids.pad, np.int64)
    for c, i in ids.chars.items(): table[ord(c)] = i
    for k, t in enumerate(texts):
        arr[k, 0], arr[k, 1:len(t) + 1], arr[k, len(t) + 1] = ids.bos, table[np.frombuffer(t.encode("ascii"), np.uint8)], ids.eos
    return arr, lens


def ensure_tokenized(cfg: dict, portion: str, portion_dir: Path, out_dir: Path, ids: TokenIds):
    """Tokenize a built portion (cached; rebuilt when the portion, the reading order or the grouping changed). Returns the arrays."""
    from .storage import Portion
    p = Portion(portion_dir)
    fp = digest({"hash": p.meta["hash"], "n": p.meta["n"], "order": cfg["reading_order"], "group": cfg["input_group_bits"],
                 "charset": cfg["charset"], "vocab": ids.vocab_size, "task": cfg["task"]})
    tj = out_dir / "tok.json"
    if not (tj.exists() and json.loads(tj.read_text())["fp"] == fp):
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "inputs.npy", tokenize_inputs(p.inputs, cfg["qr"]["version"], cfg["reading_order"], cfg["input_group_bits"], ids))
        if cfg["task"] == "decode":
            t, l = tokenize_targets(p.texts(), ids); np.save(out_dir / "targets.npy", t); np.save(out_dir / "tlens.npy", l)
        tj.write_text(json.dumps({"fp": fp}))
    return p
