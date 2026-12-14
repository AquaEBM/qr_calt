"""Text sources (downloaded once into data/sources/) and the sampling pools built from them.

A pool = the source's entries that only use characters of the global charset and fit the QR capacity, sorted by
length (stable). Length filters are therefore contiguous index ranges; a pool index identifies an entry for the 'used' stores.
"""
from __future__ import annotations

import io, json, os, urllib.request, zipfile

import numpy as np

from . import config

USER_AGENT = {"User-Agent": "qr-calt/2.0"}


def _dir():
    d = config.data_root() / "sources"; d.mkdir(parents=True, exist_ok=True); return d


def _download(url: str, timeout=300) -> bytes:
    print("downloading", url, flush=True)
    return urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=timeout).read()


def tranco_domains(src: dict) -> list[str]:
    p = _dir() / "top-1m.csv"
    if not p.exists():
        with zipfile.ZipFile(io.BytesIO(_download(src["tranco"]["url"]))) as z:
            p.write_bytes(z.read(z.namelist()[0]))
        (_dir() / "tranco_meta.json").write_text(json.dumps({"url": src["tranco"]["url"]}))
    out = []
    for line in open(p, encoding="utf-8"):
        d = line.strip().split(",")[-1].strip().lower()
        if d and d != "domain": out.append(d)
    return out


def _cached_words(lang: str, src: dict) -> list[str]:
    top_n = src["wordlists"]["top_n"]
    p = _dir() / f"words_{lang}_{top_n}.txt"
    if p.exists(): return p.read_text(encoding="utf-8").split()
    if lang == "swahili":
        dic = _dir() / "sw_TZ.dic"
        if not dic.exists(): dic.write_bytes(_download(src["wordlists"]["swahili_url"]))
        ws = [l.split("/")[0].strip().lower() for l in dic.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]]
    else:
        from wordfreq import top_n_list
        ws = top_n_list("en" if lang == "english" else "de", top_n)
        if lang == "english":
            import nltk
            nltk.download("words", quiet=True)
            from nltk.corpus import words as nw
            vocab = {x for x in nw.words() if x.islower()}
            ws = [w for w in ws if w in vocab]
    ws = list(dict.fromkeys(w for w in ws if w.isalpha() and w.islower()))
    if lang != "english":                                   # words that are also English are dropped from de / sw
        en = set(_cached_words("english", src)); ws = [w for w in ws if w not in en]
    p.write_text("\n".join(ws), encoding="utf-8")
    return ws


class Pool:
    def __init__(self, name: str, items: list[str], charset: str, max_len: int | None = None):
        cs = set(charset)
        keep = [w for w in items if (max_len is None or len(w) <= max_len) and set(w) <= cs]
        self.dropped = len(items) - len(keep)
        keep.sort(key=len)                                   # stable: ties keep the source order
        self.name, self.items = name, keep
        self.lens = np.array([len(w) for w in keep], dtype=np.int32)

    def __len__(self): return len(self.items)

    def range(self, lo: int | None, hi: int | None) -> tuple[int, int]:
        """Index range [a, b) of the entries whose length is in [lo, hi]."""
        a = 0 if lo is None else int(np.searchsorted(self.lens, lo, "left"))
        b = len(self.items) if hi is None else int(np.searchsorted(self.lens, hi, "right"))
        return a, max(a, b)


class Pools:
    """Lazily built pools of one experiment ('tranco', 'english', 'german', 'swahili')."""

    def __init__(self, cfg: dict):
        self.cfg, self._p = cfg, {}

    def get(self, name: str) -> Pool:
        if name not in self._p:
            c = self.cfg
            items = tranco_domains(c["sources"]) if name == "tranco" else _cached_words(name, c["sources"])
            pool = Pool(name, items, c["charset"], c["cap"])
            print(f"pool {name}: {len(pool)} entries usable ({pool.dropped} dropped: outside the charset / longer than the QR capacity)", flush=True)
            self._p[name] = pool
        return self._p[name]
