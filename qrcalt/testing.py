"""Test suites: inference on the test portions of a trained model; saves the success rates (exact match / mask accuracy)."""
from __future__ import annotations

import json, shutil, time

import numpy as np
import torch

from . import builder, config, storage, tokens
from .experiment import ensure_portion, out_dir
from .tokenization import ensure_tokenized


def _load(cfg, final):
    if cfg["task"] == "decode":
        from transformers import AutoModelForSeq2SeqLM
        return AutoModelForSeq2SeqLM.from_pretrained(final)
    return tokens.MaskClassifier.from_pretrained(final)


@torch.no_grad()
def predict(cfg, model, tok, inp: np.ndarray, device) -> list:
    bs, preds = cfg["inference"]["batch_size"], []
    max_len = cfg["inference"]["max_new_tokens"] or cfg["cap"] + 2
    for s in range(0, len(inp), bs):
        x = torch.from_numpy(np.asarray(inp[s:s + bs]).astype(np.int64)).to(device); am = torch.ones_like(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device != "cpu"):
            if cfg["task"] == "decode":
                out = model.generate(input_ids=x, attention_mask=am, max_length=max_len, num_beams=1, do_sample=False, forced_eos_token_id=tok.eos_token_id)
                preds += [tokens.detok(t) for t in tok.batch_decode(out, skip_special_tokens=True)]
            else:
                preds += model(input_ids=x, attention_mask=am).logits.argmax(-1).tolist()
    return preds


def run_tests(cfg: dict):
    name, h = cfg["name"], cfg["hashes"]
    rdir = config.results_dir() / name; rdir.mkdir(parents=True, exist_ok=True)
    names = list(cfg["portions"]["test"])
    todo = []
    for n in names:
        f = rdir / f"{n}.json"
        cur = json.loads(f.read_text()) if f.exists() else {}
        if cur.get("train_hash") == h["train"] and cur.get("test_hash") == h["test"][n] and cur.get("max_new_tokens") == cfg["inference"]["max_new_tokens"]:
            print(f"test '{n}' is up to date"); continue
        todo.append(n)
    if not todo: return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = tokens.build_tokenizer(cfg["charset"], cfg["input_group_bits"]); ids = tokens.token_ids(tok, cfg["charset"], cfg["input_group_bits"])
    model = _load(cfg, str(out_dir(name) / "train" / "final")).to(dev).eval()
    from .sources import Pools
    pools = Pools(cfg)
    for n in todo:
        t0, pn = time.time(), f"test_{n}"
        ensure_portion(cfg, pn, cfg["portions"]["test"][n], h["test"][n], pools)
        pd, td = builder.portion_dir(name, pn), out_dir(name) / "tokenized" / pn
        por = ensure_tokenized(cfg, pn, pd, td, ids)
        inp = np.load(td / "inputs.npy", mmap_mode="r")
        preds = predict(cfg, model, tok, inp, dev)
        ref = por.texts() if cfg["task"] == "decode" else por.masks.tolist()
        ok = np.array([p == r for p, r in zip(preds, ref)], bool)
        chunks = [{"name": c["name"], "n": c["n"], "requested": c["requested"],
                   "success": float(ok[c["start"]:c["start"] + c["n"]].mean()) if c["n"] else None} for c in por.meta["chunks"]]
        res = {"portion": n, "task": cfg["task"], "metric": "exact_match" if cfg["task"] == "decode" else "accuracy",
               "success": float(ok.mean()) if len(ok) else None, "n": int(len(ok)), "chunks": chunks,
               "train_hash": h["train"], "test_hash": h["test"][n], "max_new_tokens": cfg["inference"]["max_new_tokens"]}
        (rdir / f"{n}.json").write_text(json.dumps(res, indent=1))
        print(f"test '{n}': {res['metric']} {res['success']} (n={res['n']}) in {time.time() - t0:.0f}s", flush=True)
