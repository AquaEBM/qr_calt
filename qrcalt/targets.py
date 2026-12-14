"""Target (text) sampling and target corruption.

A target is a list of segments (sample | fixed | repeat | choice) concatenated in order. All randomness is a deterministic function of the
segment's `seed`, the sample index and the segment's position, so a build is reproducible. `sample` draws never reuse an entry claimed by
another draw of the same (source, group_id) anywhere in the dataset (claims of earlier portions are persisted and honoured when a portion is rebuilt).
"""
from __future__ import annotations

import random

import numpy as np

from .config import derive


class Exhausted(Exception):
    pass


class Ctx:
    """State of the build of one portion."""

    def __init__(self, cfg, pools, banned: dict[str, np.ndarray], portion: str):
        self.cfg, self.pools, self.portion = cfg, pools, portion
        self.banned = banned                                   # "source.group" -> bool array: claimed by other portions
        self.used_now = {}                                     # "source.group" -> bool array: claimed by this portion so far
        self.stats = {"shortage": {}, "clipped": 0, "retries": 0}

    def used(self, key):
        if key not in self.used_now: self.used_now[key] = np.zeros(len(self.pools.get(key.split(".")[0])), bool)
        return self.used_now[key]

    def blocked(self, key):
        b = self.used(key).copy()
        if key in self.banned: b |= self.banned[key]
        return b


def pick(ctx: Ctx, rng: random.Random, key: str, a: int, b: int, claimed: list) -> int:
    """One unclaimed entry index in [a, b); claims it."""
    if b <= a: raise Exhausted
    used, other = ctx.used(key), ctx.banned.get(key)
    free = lambda i: not used[i] and not (other is not None and other[i])
    for _ in range(24):
        i = rng.randrange(a, b)
        if free(i): break
    else:
        cand = [i for i in range(a, b) if free(i)]
        if not cand: raise Exhausted
        i = rng.choice(cand)
    used[i] = True; claimed.append((key, i))
    return i


class SampleState:
    def __init__(self, ctx: Ctx, j: int, attempt: int):
        self.ctx, self.j, self.attempt, self.rngs, self.claimed = ctx, j, attempt, {}, []

    def rng(self, node) -> random.Random:
        r = self.rngs.get(node["id"])
        if r is None:
            r = self.rngs[node["id"]] = random.Random(derive("n", node["seed"], self.j, node["id"], *((self.attempt,) if self.attempt else ())))
        return r


def gen_segments(segs, st: SampleState) -> str:
    out = []
    for s in segs:
        t = s["type"]
        if t == "fixed": out.append(s["value"])
        elif t == "sample":
            pool = st.ctx.pools.get(s["source"]); a, b = pool.range(s["min_length"], s["max_length"])
            out.append(pool.items[pick(st.ctx, st.rng(s), f"{s['source']}.{s['group_id']}", a, b, st.claimed)])
        elif t == "repeat":
            for _ in range(st.rng(s).randint(s["count_start"], s["count_end"])): out.append(gen_segments(s["segments"], st))
        else:
            r, n = st.rng(s), len(s["options"])
            out.append(gen_segments(s["options"][r.choices(range(n), s["weights"])[0] if s["weights"] else r.randrange(n)], st))
    return "".join(out)


def generate(segments: list, n: int, ctx: Ctx, ci: int) -> list[str]:
    """Texts of one chunk (fewer than n only if the sources are exhausted; logged in ctx.stats)."""
    cfg, key = ctx.cfg, f"{ctx.portion}/{ci}"
    if len(segments) == 1 and segments[0]["type"] == "sample":          # one sample segment: drawn in one vectorised step
        s = segments[0]; pool = ctx.pools.get(s["source"]); a, b = pool.range(s["min_length"], s["max_length"]); k = f"{s['source']}.{s['group_id']}"
        cand = np.flatnonzero(~ctx.blocked(k)[a:b]) + a
        idx = np.random.default_rng(derive("fast", s["seed"], s["source"], s["min_length"], s["max_length"])).permutation(cand)[:n]
        ctx.used(k)[idx] = True
        if len(idx) < n: ctx.stats["shortage"][key] = n - len(idx)
        return [pool.items[i] for i in idx]
    texts, fails = [], 0
    for j in range(n):
        for attempt in range(cfg["max_retries"] + 1):
            st = SampleState(ctx, j, attempt)
            try:
                t = gen_segments(segments, st)
            except Exhausted:
                for k, i in st.claimed: ctx.used(k)[i] = False
                t = None; break
            if 0 < len(t) <= cfg["cap"]: break
            if attempt < cfg["max_retries"]:
                for k, i in st.claimed: ctx.used(k)[i] = False
                ctx.stats["retries"] += 1
        else:                                                  # still not fitting: clip (last resort)
            t = t[:cfg["cap"]]; ctx.stats["clipped"] += 1
        if t:
            texts.append(t); fails = 0
        else:
            fails += 1
            if fails >= 1000: break
    if len(texts) < n: ctx.stats["shortage"][key] = n - len(texts)
    return texts


# ------------------------------------------------------------ corruption
def _units(text, step):
    prot = set(step["protect"])
    toks, cur = [], []
    for i, ch in enumerate(text):
        if ch in prot:
            if cur: toks.append(cur); cur = []
        else:
            cur.append(i)
    if cur: toks.append(cur)
    if step["tokens"] is not None:
        toks = [toks[k] for k in step["tokens"] if -len(toks) <= k < len(toks)]
    return toks if step["type"] != "remap" and step.get("per") == "token" else ([[i for t in toks for i in t]] if toks else [])


def corrupt_text(text: str, steps: list, rng: random.Random) -> str:
    for st in steps:
        chars = list(text)
        if st["type"] == "remap":
            pos = [i for u in _units(text, st) for i in u if chars[i] in st["map"]]
            pick_ = [i for i in pos if rng.random() < st["prob"]] or ([rng.choice(pos)] if pos and st["min_one"] else [])
            for i in pick_: chars[i] = st["map"][chars[i]]
        else:
            for unit in _units(text, st):
                k = len(unit) if st["count"] == "all" else min(rng.randint(*st["count"]), len(unit))
                sel = rng.sample(unit, k)
                if st["type"] == "shuffle":
                    vals = [chars[i] for i in sel]; rng.shuffle(vals)
                    for i, v in zip(sel, vals): chars[i] = v
                else:
                    for i in sel:
                        alt = [c for c in st["alphabet"] if c != chars[i]]
                        if alt: chars[i] = rng.choice(alt)
        text = "".join(chars)
    return text
