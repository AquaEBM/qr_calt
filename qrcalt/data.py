"""Data construction (all settings from config/data.yaml).

  python -m qrcalt.data tranco                 # download the current Tranco top-1M (+ sha256/date)
  python -m qrcalt.data build [names|all] [--rebuild]   # QR datasets: `bits # target` files under data/<name>/ (+ meta.json with the split)
  python -m qrcalt.data gen                    # the 8 generalization test sets
"""
from __future__ import annotations

import argparse, hashlib, io, json, os, re, time, urllib.request, zipfile
from multiprocessing import Pool

import numpy as np
import segno

from . import config, layout as L


def root(): return config.data_root()
def out_dir(name): return os.path.join(root(), name)


def capacity(version, ec):
    """Max byte-mode characters (4 mode + 8 count bits, versions 1-9)."""
    return (L.CODEWORDS[(version, ec)][1] * 8 - 12) // 8


# ------------------------------------------------------------------ tranco
def fetch_tranco(force=False):
    p = os.path.join(root(), "top-1m.csv")
    if os.path.exists(p) and not force:
        return p
    url = config.load("data")["tranco"]["url"]
    os.makedirs(root(), exist_ok=True)
    print("downloading", url)
    raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "qr-calt/1.0"}), timeout=300).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        content = z.read(z.namelist()[0])
    open(p, "wb").write(content)
    json.dump({"url": url, "downloaded": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": hashlib.sha256(content).hexdigest()},
              open(os.path.join(root(), "tranco_meta.json"), "w"), indent=1)
    return p


def load_domains(path=None):
    """Rank-ordered domains; accepts `rank,domain` and header-`domain` files."""
    out = []
    with open(path or fetch_tranco(), encoding="utf-8") as f:
        for line in f:
            d = line.strip().split(",")[-1].strip().lower()
            if d and d != "domain":
                out.append(d)
    return out


def usable(domains, maxlen, cap):
    rx = re.compile(config.load("data")["filters"]["charset_regex"])
    m = min(maxlen, cap)
    return [d for d in domains if len(d) <= m and rx.match(d)]


# ------------------------------------------------------------------ qr
def encode(domain, version, ec, mask):
    q = segno.make(domain, version=version, error=ec, mask=mask, mode="byte", micro=False, boost_error=False)
    assert q.version == version, (domain, q.version)
    return "".join(map(str, np.array(q.matrix, dtype=np.uint8).ravel().tolist())), q.mask


def _enc(a): return encode(*a)


def encode_many(domains, version, ec, mask, procs):
    jobs = [(d, version, ec, mask) for d in domains]
    if procs <= 1 or len(jobs) < 2000:
        return [encode(*j) for j in jobs]
    with Pool(procs) as p:
        return p.map(_enc, jobs, chunksize=2000)


def write_raw(path, bits, targets):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for b, t in zip(bits, targets):
            f.write(f"{b} # {t}\n")


def random_split(lst, n_train, n_test, seed):
    """Seeded random split of `lst` (rank order is ignored): disjoint random test and train samples (each kept in rank order
    for readability) plus the remaining domains in random order."""
    perm = np.random.default_rng(seed).permutation(len(lst))
    pick = lambda idx: [lst[i] for i in idx]
    return pick(np.sort(perm[:n_test])), pick(np.sort(perm[n_test:n_test + n_train])), pick(perm[n_test + n_train:])   # test, train, rest


def split_cfg(kind, cfg):
    """The configuration values a dataset's sampling depends on (stored in meta.json, verified before every run)."""
    sp = cfg["split"]
    assert sp["selection"] == "random", "only random sampling is implemented"
    if kind == "main": return dict(sp)
    if kind == "auto": return {"n_train": sp["n_train"], "seed": sp["seed"], "selection": sp["selection"], "test_per_mask": cfg["auto_mask"]["test_per_mask"]}
    return {**cfg["mask_classification"], "seed": sp["seed"], "selection": sp["selection"]}


def write_meta(name, sp, cfg, **extra):
    json.dump({**sp, "split_cfg": split_cfg(sp["kind"], cfg), **extra}, open(os.path.join(out_dir(name), "meta.json"), "w"), indent=1)


def dataset_is_current(name, cfg=None) -> bool:
    cfg = cfg or config.load("data")
    p = os.path.join(out_dir(name), "meta.json")
    return os.path.exists(p) and json.load(open(p)).get("split_cfg") == split_cfg(cfg["datasets"][name]["kind"], cfg)


def check_dataset(name):
    """Refuse to train/evaluate on a dataset built with a different split (e.g. an old last-1000 split)."""
    if not dataset_is_current(name):
        raise SystemExit(f"dataset '{name}' in {out_dir(name)} was built with a different split than config/data.yaml "
                         f"(or has no meta.json). Rebuild it:  python -m qrcalt.data build {name} --rebuild")


def build_main(name, sp, domains, procs, cfg):
    v, ec, mask = sp["version"], sp["ec"], sp["mask"]
    n_train, n_test, seed = cfg["split"]["n_train"], cfg["split"]["n_test"], cfg["split"]["seed"]
    lst = usable(domains, sp["maxlen"], capacity(v, ec))
    if len(lst) < n_train + n_test:
        print(f"WARNING {name}: only {len(lst)} usable domains; shrinking train to {len(lst) - n_test}")
        n_train = len(lst) - n_test
    test, train, _ = random_split(lst, n_train, n_test, seed)
    for split, doms in (("train", train), ("test", test)):
        write_raw(os.path.join(out_dir(name), f"{split}_raw.txt"), [e[0] for e in encode_many(doms, v, ec, mask, procs)], doms)
    write_meta(name, sp, cfg, n_train=len(train), n_test=len(test), pool=len(lst))


def build_auto(name, sp, domains, procs, cfg):
    """Mask picked by the standard penalty rule. Train: random sample; test: `test_per_mask` samples per mask drawn from the
    remaining domains in random order."""
    v, ec = sp["version"], sp["ec"]
    n_train, per_mask = cfg["split"]["n_train"], cfg["auto_mask"]["test_per_mask"]
    lst = usable(domains, sp["maxlen"], capacity(v, ec))
    _, tr, rest = random_split(lst, n_train, 0, cfg["split"]["seed"])
    enc = encode_many(tr, v, ec, None, procs)
    write_raw(os.path.join(out_dir(name), "train_raw.txt"), [e[0] for e in enc], tr)
    hist = np.bincount([e[1] for e in enc], minlength=8)
    pos, buckets = 0, {m: [] for m in range(8)}
    while min(len(b) for b in buckets.values()) < per_mask and pos < len(rest):
        chunk = rest[pos: pos + 20000]; pos += 20000
        for (b, m), d in zip(encode_many(chunk, v, ec, None, procs), chunk):
            if len(buckets[m]) < per_mask:
                buckets[m].append((b, d))
    short = {m: len(b) for m, b in buckets.items() if len(b) < per_mask}
    if short: print("WARNING masks short of test samples:", short)
    rows = [(m, b, d) for m in range(8) for b, d in buckets[m]]
    write_raw(os.path.join(out_dir(name), "test_raw.txt"), [r[1] for r in rows], [r[2] for r in rows])
    open(os.path.join(out_dir(name), "test_mask.txt"), "w").write("\n".join(str(r[0]) for r in rows))
    write_meta(name, sp, cfg, train_mask_hist=hist.tolist(), train_mask_pct=(100 * hist / hist.sum()).round(2).tolist())


def build_maskcls(name, sp, domains, procs, cfg):
    """8-way mask classification: random train / test domains (disjoint), each rendered with every mask."""
    v, ec = sp["version"], sp["ec"]
    n_tr, n_te = cfg["mask_classification"]["n_train_domains"], cfg["mask_classification"]["n_test_domains"]
    lst = usable(domains, sp["maxlen"], capacity(v, ec))
    test, train, _ = random_split(lst, n_tr, n_te, cfg["split"]["seed"])
    for split, doms in (("train", train), ("test", test)):
        bits, tg = [], []
        for m in range(8):
            bits += [e[0] for e in encode_many(doms, v, ec, m, procs)]; tg += [str(m)] * len(doms)
        write_raw(os.path.join(out_dir(name), f"{split}_raw.txt"), bits, tg)
    write_meta(name, sp, cfg)


# -------------------------------------------------- generalization sets
def clean_words(lang, gc, english=None):
    """ascii a-z words; en/de from wordfreq, sw from a Hunspell dictionary; en is NLTK-dictionary filtered;
    de/sw words that are also English are dropped."""
    lo, hi = gc["word_len"]
    rx = re.compile(rf"[a-z]{{{lo},{hi}}}")
    if lang == "sw":
        p = os.path.join(root(), "wordlists", "sw_TZ.dic")
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True); urllib.request.urlretrieve(gc["swahili_wordlist_url"], p)
        ws = [l.split("/")[0].strip() for l in open(p, encoding="utf-8", errors="ignore").read().splitlines()[1:]]
        ws = [w for w in ws if rx.fullmatch(w)]
    else:
        from wordfreq import top_n_list
        ws = [w for w in top_n_list(lang, gc["wordfreq_top_n"]) if rx.fullmatch(w)]
        if lang == "en":
            import nltk
            nltk.download("words", quiet=True)
            from nltk.corpus import words as nw
            vocab = {x for x in nw.words() if x.islower()}
            ws = [w for w in ws if w in vocab]
    if english is not None:
        ws = [w for w in ws if w not in english]
    return list(dict.fromkeys(ws))


def compose(rng, w1s, w2s, n, gc, with_tld=True):
    lo, hi = gc["first_word_len"]
    first = [w for w in w1s if lo <= len(w) <= hi]
    out, seen, tries = [], set(), 0
    while len(out) < n and tries < n * 200:
        tries += 1
        d = rng.choice(first) + rng.choice(w2s) + ("." + rng.choice(gc["tlds"]) if with_tld else "")
        if len(d) <= gc["max_domain_len"] and d not in seen:
            seen.add(d); out.append(d)
    assert len(out) == n, f"could only compose {len(out)} domains"
    return out


def misspell(w, rng):
    i = int(rng.integers(len(w)))
    return w[:i] + rng.choice([x for x in "abcdefghijklmnopqrstuvwxyz" if x != w[i]]) + w[i + 1:]


def leet(w, rng, gc):
    m = gc["leetspeak"]["map"]
    idx = [i for i, ch in enumerate(w) if ch in m]
    if not idx: return w
    pick = {i for i in idx if rng.random() < gc["leetspeak"]["replace_prob"]} or {int(rng.choice(idx))}
    return "".join(m[ch] if i in pick else ch for i, ch in enumerate(w))


def build_generalization(procs):
    gc = config.load("data")["generalization"]
    n, rng = gc["n"], np.random.default_rng(gc["seed"])
    en = clean_words("en", gc); en_set = set(en)
    de, sw = clean_words("de", gc, en_set), clean_words("sw", gc, en_set)
    shuf = lambda w: "".join(rng.permutation(list(w)))
    sets = {"english": compose(rng, en, en, n, gc), "german": compose(rng, de, de, n, gc), "swahili": compose(rng, sw, sw, n, gc),
            "shuffle": compose(rng, [shuf(w) for w in en], [shuf(w) for w in en], n, gc),
            "misspelled": compose(rng, [misspell(w, rng) for w in en], [misspell(w, rng) for w in en], n, gc),
            "leetspeak": compose(rng, [leet(w, rng, gc) for w in en], [leet(w, rng, gc) for w in en], n, gc),
            "no_tld": compose(rng, en, en, n, gc, with_tld=False)}
    lo, hi = gc["random_alphabet_len"]; alpha, seen = [], set()
    while len(alpha) < n:
        d = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), size=int(rng.integers(lo, hi + 1)))) + "." + rng.choice(gc["tlds"])
        if d not in seen: seen.add(d); alpha.append(d)
    sets["random_alphabet"] = alpha
    for name, doms in sets.items():
        enc = encode_many(doms, 3, "L", 0, procs)
        write_raw(os.path.join(root(), "generalization", name, "test_raw.txt"), [e[0] for e in enc], doms)
        print("generalization", name, len(doms), doms[:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tranco", "build", "gen"]); ap.add_argument("names", nargs="*")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--tranco", default=None, help="use this local list instead of downloading")
    ap.add_argument("--rebuild", action="store_true", help="rebuild datasets that exist (also needed for datasets built with an outdated split)")
    a = ap.parse_args()
    if a.cmd == "tranco": print(fetch_tranco(force=True)); return
    if a.cmd == "gen": build_generalization(a.procs); return
    cfg = config.load("data"); domains = load_domains(a.tranco)
    names = list(cfg["datasets"]) if (not a.names or a.names == ["all"]) else a.names
    for nm in names:
        if os.path.exists(os.path.join(out_dir(nm), "test_raw.txt")) and not a.rebuild:
            print("skip (exists)" if dataset_is_current(nm, cfg) else f"STALE (different split than config/data.yaml) - rerun with --rebuild: {nm}"); continue
        sp, t = cfg["datasets"][nm], time.time()
        {"main": build_main, "auto": build_auto, "maskcls": build_maskcls}[sp["kind"]](nm, sp, domains, a.procs, cfg)
        print(f"built {nm} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
