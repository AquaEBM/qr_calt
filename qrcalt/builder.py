"""Dataset building: targets (sequential, deterministic) -> QR rendering + input corruption (parallel) -> compact files."""
from __future__ import annotations

import random, time
from multiprocessing import Pool as ProcPool
from pathlib import Path

import numpy as np

from . import layout as L, render, storage, targets
from .config import derive, outputs_dir
from .sources import Pools


def portion_dir(exp: str, portion: str) -> Path:
    return outputs_dir() / exp / "data" / portion


def banned_from(exp: str, pools: Pools, exclude: str) -> dict[str, np.ndarray]:
    """Boolean arrays (per "source.group") of the entries claimed by every *other* built portion."""
    out = {}
    root = outputs_dir() / exp / "data"
    for d in sorted(root.iterdir()) if root.exists() else []:
        if d.name == exclude or not storage.exists(d): continue
        for key, idx in storage.Portion(d).used().items():
            if key not in out: out[key] = np.zeros(len(pools.get(key.split(".")[0])), bool)
            out[key][idx] = True
    return out


def build_portion(cfg: dict, portion: str, chunks: list, procs: int | None = None, pools: Pools | None = None) -> dict:
    """Build one portion ('train', 'eval' or 'test_<name>') and write it. Returns its meta."""
    exp, v, ec, t0 = cfg["name"], cfg["qr"]["version"], cfg["qr"]["ec"], time.time()
    pools = pools or Pools(cfg)
    ctx = targets.Ctx(cfg, pools, banned_from(exp, pools, portion), portion)
    texts, bounds = [], []
    for ci, ch in enumerate(chunks):
        tx = targets.generate(ch["target"], ch["count"], ctx, ci)
        if ch["target_corruption"]:
            tx = [targets.corrupt_text(t, ch["target_corruption"], random.Random(derive("tc", cfg["data_seed"], portion, ci, j))) for j, t in enumerate(tx)]
        bounds.append((len(texts), len(tx))); texts += tx
    n = len(texts)
    inputs = np.zeros((n, -(-L.size_of(v) ** 2 // 8)), np.uint8); masks = np.zeros(n, np.uint8)
    jobs = []
    for ci, (ch, (s, m)) in enumerate(zip(chunks, bounds)):
        spec = {"version": v, "ec": ec, "input": ch["input"], "input_corruption": ch["input_corruption"],
                "seed": cfg["data_seed"], "portion": portion, "ci": ci}
        jobs += [(spec, texts[s + k:s + k + 1000], k) for k in range(0, m, 1000)]
    starts = [s + k for ci, (s, m) in enumerate(bounds) for k in range(0, m, 1000)]
    procs = procs or __import__("os").cpu_count()
    with ProcPool(procs) as p:
        unplaced = 0
        for st, (b, mk, u) in zip(starts, p.imap(render.render_batch, jobs)):
            inputs[st:st + len(mk)], masks[st:st + len(mk)] = b, mk; unplaced += u
    st_ = ctx.stats
    meta = {"hash": cfg["hashes"]["data"] if portion in ("train", "eval") else cfg["hashes"]["test"][portion[5:]],
            "n": n, "task": cfg["task"],
            "chunks": [{"name": ch["name"], "start": s, "n": m, "requested": ch["count"]} for ch, (s, m) in zip(chunks, bounds)],
            "shortage": st_["shortage"], "clipped": st_["clipped"], "retries": st_["retries"], "unplaced_bursts": unplaced,
            "seconds": round(time.time() - t0, 1)}
    storage.write_portion(portion_dir(exp, portion), inputs, masks, texts if cfg["task"] == "decode" else None, ctx.used_now, meta)
    for k, miss in st_["shortage"].items():
        print(f"WARNING {exp}/{portion}: chunk {k} short of {miss} samples (sources exhausted)", flush=True)
    if st_["clipped"]: print(f"WARNING {exp}/{portion}: {st_['clipped']} targets clipped to the QR capacity", flush=True)
    if unplaced: print(f"WARNING {exp}/{portion}: {unplaced} bursts could not be placed", flush=True)
    print(f"built {exp}/{portion}: {n} samples in {meta['seconds']}s", flush=True)
    return meta
