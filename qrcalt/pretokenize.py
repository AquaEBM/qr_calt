"""Offline tokenization: tokenize each dataset ONCE (reorder + 4-bit grouping + CALT tokenizer) and store the ids as .npy files.

  data/<dataset>/tokenized/v{version}_o{order}_g{group}_{train|test}/
      inputs.npy (uint8 [N, L], incl. <s>/</s>)   input_len.npy   targets.npy   target_len.npy
      bits.npy (np.packbits of the raw row-major bits, only needed by data-augmentation runs)   meta.json (fingerprint)

Training reads these arrays through CALT's pre-tokenized path (no tokenizer, no string handling per batch).
Caches are built automatically on first use (file-locked, so concurrent jobs wait for one builder) and rebuilt when the raw
file, the vocabulary or the settings change.   Pre-build:  python -m qrcalt.pretokenize --all     (or --exp NAME ...)
Data-augmentation runs corrupt the raw bits differently in every batch, so their *inputs* are corrupted -> reordered -> packed ->
mapped to ids by a table lookup at batch time (same ids as the tokenizer would give; tests check this); targets are still pre-tokenized.
"""
from __future__ import annotations

import argparse, fcntl, hashlib, json, os, shutil
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from . import config, layout as L
from .tokens import QRCollator, build_tokenizer, pack_bits

FORMAT = 1


def raw_path(dataset, split): return Path(config.data_root()) / dataset / f"{split}_raw.txt"
def cache_dir(dataset, split, version, order, group):
    return Path(config.data_root()) / dataset / "tokenized" / f"v{version}_o{order}_g{group}_{split}"


def fingerprint(dataset, split, version, order, group, tok) -> str:
    with open(raw_path(dataset, split), "rb") as f:
        raw = hashlib.file_digest(f, "sha256").hexdigest()
    return config.digest({"raw": raw, "vocab": tok.get_vocab(), "version": version, "order": order, "group": group, "format": FORMAT})


def _build(dataset, split, version, order, group, tok, out: Path, chunk=20000):
    size = L.size_of(version)
    ins, tgs, bits_all = [], [], []
    def flush(lines):
        bit_s, tgt_s = zip(*[l.rstrip("\n").split(" # ", 1) for l in lines])
        bits = (np.frombuffer("".join(bit_s).encode(), dtype=np.uint8) - 48).reshape(len(lines), -1)
        assert bits.shape[1] == size * size, f"{dataset}: expected {size * size} bits per line, got {bits.shape[1]}"
        strs = [pack_bits(L.change_order(b, size, order), group) for b in bits]
        ins.extend(tok(strs, padding=False, return_attention_mask=False)["input_ids"])
        tgs.extend(tok([" ".join(t.strip()) for t in tgt_s], padding=False, return_attention_mask=False)["input_ids"])
        bits_all.append(np.packbits(bits, axis=1))
    buf = []
    with open(raw_path(dataset, split)) as f:
        for line in f:
            buf.append(line)
            if len(buf) == chunk: flush(buf); buf = []
    if buf: flush(buf)
    assert len(tok) < 256
    def pad(seqs):
        ln = np.array([len(s) for s in seqs], dtype=np.int32); arr = np.full((len(seqs), ln.max()), tok.pad_token_id, dtype=np.uint8)
        for i, s in enumerate(seqs): arr[i, :len(s)] = s
        return arr, ln
    (inputs, ilen), (targets, tlen) = pad(ins), pad(tgs)
    out.mkdir(parents=True)
    for name, arr in (("inputs", inputs), ("input_len", ilen), ("targets", targets), ("target_len", tlen), ("bits", np.concatenate(bits_all))):
        np.save(out / f"{name}.npy", arr)
    return len(ins)


def ensure_tokenized(dataset, split, version, order, group) -> Path:
    """Return the cache directory, (re)building it when missing or stale."""
    tok = build_tokenizer(group)
    d = cache_dir(dataset, split, version, order, group); d.parent.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(dataset, split, version, order, group, tok)
    with open(d.parent / f".{d.name}.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)                       # one builder; concurrent jobs wait and then find it ready
        meta = d / "meta.json"
        if meta.exists() and json.load(open(meta)).get("fingerprint") == fp:
            return d
        tmp = d.parent / f"{d.name}.tmp"; shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(d, ignore_errors=True)
        print(f"tokenizing {dataset}/{split} (v{version}, order {order}, {group}-bit tokens) ...", flush=True)
        n = _build(dataset, split, version, order, group, tok, tmp)
        json.dump({"fingerprint": fp, "n": n}, open(tmp / "meta.json", "w"))
        os.replace(tmp, d)
        return d


class PretokDataset(Dataset):
    """Items for CALT's pre-tokenized collator path. use_bits=True (data augmentation) yields the raw bits + tokenized target instead."""

    def __init__(self, directory, indices=None, use_bits=False, augment=False):
        self.dir = Path(directory)
        ld = lambda n: np.load(self.dir / f"{n}.npy", mmap_mode="r")
        self.inp, self.ilen, self.tgt, self.tlen, self.bits = ld("inputs"), ld("input_len"), ld("targets"), ld("target_len"), ld("bits")
        self.nbits = None
        self.idx = np.arange(len(self.ilen)) if indices is None else np.asarray(indices)
        self.use_bits, self.augment = use_bits, augment

    def subset(self, indices, use_bits=None, augment=None):
        new = object.__new__(PretokDataset); new.__dict__.update(self.__dict__)
        new.idx = self.idx[np.asarray(indices)]
        if use_bits is not None: new.use_bits = use_bits
        if augment is not None: new.augment = augment
        return new

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i]); target = self.tgt[j, :self.tlen[j]].tolist()
        if self.use_bits:
            return {"bits": np.unpackbits(self.bits[j]), "target": target, "augment": self.augment}   # padded to a multiple of 8; sliced in the collator
        return {"input": self.inp[j, :self.ilen[j]].tolist(), "target": target}


class PretokCollator(QRCollator):
    """CALT collator on pre-tokenized items. Clean items go straight to CALT's pad+tensorize path;
    raw-bit items (data augmentation) are corrupted -> reordered -> packed -> id lookup, then take the same path."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.table = np.array([self.tokenizer.convert_tokens_to_ids(f"B{v}") for v in range(2 ** self.group)])
        self.bos, self.eos = self.tokenizer.bos_token_id, self.tokenizer.eos_token_id
        self.weights = 1 << np.arange(self.group - 1, -1, -1)

    def __call__(self, batch):
        from calt.io.base import StandardDataCollator
        if "bits" not in batch[0]:
            return StandardDataCollator.__call__(self, batch)
        k_flip = k_burst = 0
        if self.damage:                                                   # same random draws, in the same order, as QRCollator
            k_flip = int(self.rng.integers(0, self.aug["max_flip"] + 1)); k_burst = int(self.rng.integers(0, self.aug["max_burst"] + 1))
        items = []
        for it in batch:
            bits = it["bits"][: self.size * self.size]
            if self.damage and it["augment"]: bits = self._corrupt(bits, k_flip, k_burst)
            g = np.pad(L.change_order(bits, self.size, self.order_type), (0, (-self.size * self.size) % self.group)).reshape(-1, self.group)
            items.append({"input": [self.bos, *self.table[g @ self.weights].tolist(), self.eos], "target": it["target"]})
        return StandardDataCollator.__call__(self, items)


def main():
    from .experiments_util import model_experiments
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    seen = set()
    for name, e in model_experiments(a.exp if not a.all else None).items():
        cg = config.load("corruption")["input_group_bits"]
        for split in ("train", "test"):
            key = (e["dataset"], split, e["version"], e["order"], cg)
            if key not in seen: seen.add(key); ensure_tokenized(*key)
    print("tokenized caches ready:", len(seen))


if __name__ == "__main__":
    main()
