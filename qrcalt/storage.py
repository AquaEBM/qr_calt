"""Compact on-disk datasets.

outputs/<exp>/data/<portion>/
  inputs.npy    uint8 [N, ceil(size^2/8)]  the QR modules as raw packed bits (row-major, np.packbits)
  masks.npy     uint8 [N]                  mask pattern of every code (the label of the classify_mask task)
  targets.npz   compressed concatenated utf-8 targets + lengths   (decode task only)
  used.npz      entries claimed by `sample` draws, per "source.group"
  meta.json     counts, chunk boundaries, build statistics, hash
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def write_portion(d: Path, inputs, masks, texts, used: dict, meta: dict):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "inputs.npy", inputs); np.save(d / "masks.npy", masks)
    if texts is not None:
        enc = [t.encode("ascii") for t in texts]
        np.savez_compressed(d / "targets.npz", data=np.frombuffer(b"".join(enc), np.uint8), lens=np.array([len(e) for e in enc], np.uint32))
    np.savez_compressed(d / "used.npz", **{k: np.flatnonzero(v).astype(np.int64) for k, v in used.items()})
    (d / "meta.json").write_text(json.dumps(meta, indent=1))       # written last: its presence marks a complete portion


class Portion:
    def __init__(self, d: Path):
        self.dir = Path(d)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.inputs = np.load(self.dir / "inputs.npy", mmap_mode="r")
        self.masks = np.load(self.dir / "masks.npy")

    def __len__(self): return len(self.masks)

    def texts(self) -> list[str] | None:
        p = self.dir / "targets.npz"
        if not p.exists(): return None
        z = np.load(p); raw, ends = z["data"].tobytes(), np.cumsum(z["lens"])
        return [raw[e - l:e].decode("ascii") for e, l in zip(ends, z["lens"])]

    def used(self) -> dict[str, np.ndarray]:
        z = np.load(self.dir / "used.npz"); return {k: z[k] for k in z.files}


def exists(d: Path) -> bool: return (Path(d) / "meta.json").exists()
def read_meta(d: Path) -> dict: return json.loads((Path(d) / "meta.json").read_text())
