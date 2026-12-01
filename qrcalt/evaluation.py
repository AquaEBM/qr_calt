"""Evaluation of trained models (clean / corrupted / generalization / per-mask) and of the pyzbar baseline."""
from __future__ import annotations

import json, os, time

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM

from . import config, layout as L, runs
from .tokens import QRCollator, QRDataset, build_tokenizer, detok


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def sim(a, b): return 1 - lev(a, b) / max(len(a), len(b), 1)
def bits_of(s): return np.frombuffer(s.encode(), dtype=np.uint8) - 48
def to_str(b): return "".join(map(str, b.tolist()))


def read_pairs(path):
    ds = QRDataset.from_file(path)
    return ds.input_texts, ds.target_texts


def corrupt_set(inputs, version, kind, k, seed, bursts, pool=None):
    code = {"flip": 1, "burst": 2, "dc": 3, "ecc": 4}[kind]
    rng = np.random.default_rng([seed, k, code])
    out = []
    for s in inputs:
        b = bits_of(s)
        if k > 0:
            if kind == "flip": b, _ = L.flip_random(b, version, k, rng)
            elif kind == "burst": b, _ = L.burst_boxes(b, version, k, rng, bursts["mode"], box=bursts["size"])
            else: b, _ = L.flip_in(b, pool, k, rng)
        out.append(to_str(b))
    return out


class Decoder:
    def __init__(self, run_dir, version, order, group, device, ev):
        self.tok = build_tokenizer(group)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(f"{run_dir}/final").to(device).eval()
        self.col = QRCollator(self.tok, version, order, group)
        self.device, self.bs, self.max_new = device, ev["batch_size"], ev["max_new_tokens"]

    @torch.no_grad()
    def predict(self, inputs):
        preds = []
        for i in range(0, len(inputs), self.bs):
            b = self.col([{"input": s, "target": "a"} for s in inputs[i:i + self.bs]])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device != "cpu"):
                out = self.model.generate(input_ids=b["input_ids"].to(self.device), attention_mask=b["attention_mask"].to(self.device),
                                          max_length=self.max_new, num_beams=1, do_sample=False)
            preds += [detok(t) for t in self.tok.batch_decode(out, skip_special_tokens=True)]
        return preds


def score(preds, targets):
    return {"success": float(np.mean([p == t for p, t in zip(preds, targets)])),
            "similarity": float(np.mean([sim(p, t) for p, t in zip(preds, targets)])), "n": len(targets)}


def evaluate(cfg: dict, run: runs.Run) -> None:
    ex, ev = cfg["experiment"], cfg["eval"]
    rdir = run.dir("results"); rdir.mkdir(parents=True, exist_ok=True)
    ehash = config.eval_hash(cfg)
    res_path, samp_path = rdir / "eval.json", rdir / "samples.json"
    res = json.load(open(res_path)) if res_path.exists() else {}
    if res.get("_eval_hash") != ehash:
        res = {"_eval_hash": ehash}                    # eval config changed -> recompute every suite
    samples = json.load(open(samp_path)) if samp_path.exists() else {}

    if ex["task"] == "maskcls":                        # accuracy was computed at the end of training
        res["maskcls"] = {"accuracy": json.load(open(run.dir("runs") / "result.json"))["exact_match_clean_test"]}
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        group, ver, ec = cfg["corruption"]["input_group_bits"], ex["version"], ex["ec"]
        dec = Decoder(str(run.dir("runs")), ver, ex["order"], group, dev, ev)
        droot = os.path.join(config.data_root(), ex["dataset"])
        inputs, targets = read_pairs(f"{droot}/test_raw.txt")
        flips, bursts, seed = list(range(ev["flips"]["min"], ev["flips"]["max"] + 1)), ev["bursts"], ev["seed"]
        burst_ks = list(range(bursts["min"], bursts["max"] + 1))
        cs = lambda kind, k, data=inputs, v=ver, pool=None: corrupt_set(data, v, kind, k, seed, bursts, pool)
        for suite in ex["suites"]:
            if suite in res:
                continue
            t0 = time.time()
            if suite == "clean":
                p = dec.predict(inputs); res["clean"] = score(p, targets); samples["clean"] = list(zip(targets, p))[:50]
            elif suite == "flip":
                res["flip"] = {}
                for k in flips:
                    p = dec.predict(cs("flip", k)); res["flip"][k] = score(p, targets)
                    if k == flips[-1]: samples["flip_max"] = list(zip(targets, p))[:50]
            elif suite == "burst":
                res["burst"] = {k: score(dec.predict(cs("burst", k)), targets) for k in burst_ks}
            elif suite == "dcecc":
                sr = L.split_regions(ver, ec)
                res["dcecc"] = {name: {k: score(dec.predict(cs(name, k, pool=sr[name])), targets) for k in flips} for name in ("dc", "ecc")}
            elif suite == "gen":
                gc = ev["generalization"]; res["gen"], res["gen_flip"] = {}, {}
                for s in gc["sets"]:
                    gi, gt = read_pairs(os.path.join(config.data_root(), "generalization", s, "test_raw.txt"))
                    p = dec.predict(gi); res["gen"][s] = score(p, gt); samples[f"gen_{s}"] = list(zip(gt, p))[:50]
                    if s in gc["flip_curve_sets"]:
                        res["gen_flip"][s] = {k: score(dec.predict(cs("flip", k, gi, 3)), gt) for k in flips}
            elif suite == "permask":
                masks = [int(x) for x in open(f"{droot}/test_mask.txt").read().split()]
                p = dec.predict(inputs); res["permask"] = {}
                for m in range(8):
                    idx = [i for i, mk in enumerate(masks) if mk == m]
                    res["permask"][m] = score([p[i] for i in idx], [targets[i] for i in idx]) if idx else None
            else:
                raise ValueError(f"unknown suite {suite}")
            print(f"{run.exp}/{run.ts} suite {suite} done in {time.time() - t0:.0f}s", flush=True)
            json.dump(res, open(res_path, "w"), indent=1); json.dump(samples, open(samp_path, "w"), indent=1)
    json.dump(res, open(res_path, "w"), indent=1); json.dump(samples, open(samp_path, "w"), indent=1)
    runs.update_status(run.exp, run.ts, eval_done=True, eval_hash=ehash)


def pyzbar_ok(bitstr, target, px, quiet):
    from pyzbar.pyzbar import decode
    n = int(round(len(bitstr) ** 0.5))
    m = np.pad(bits_of(bitstr).reshape(n, n), quiet)
    d = decode(np.kron((1 - m) * 255, np.ones((px, px))).astype(np.uint8))
    return bool(d) and d[0].data.decode("utf-8", "ignore") == target


def baseline(cfg: dict, run: runs.Run) -> None:
    """pyzbar success on the same corrupted inputs as the models + Theorem 4.1 curve."""
    ex, ev = cfg["experiment"], cfg["eval"]
    rdir = run.dir("results"); rdir.mkdir(parents=True, exist_ok=True)
    inputs, targets = read_pairs(os.path.join(config.data_root(), ex["dataset"], "test_raw.txt"))
    ver, ec, bursts, seed, bz = ex["version"], ex["ec"], ev["bursts"], ev["seed"], ev["baseline"]
    flips = range(ev["flips"]["min"], ev["flips"]["max"] + 1)
    ok = lambda c: float(np.mean([pyzbar_ok(x, t, bz["module_pixels"], bz["quiet_zone_modules"]) for x, t in zip(c, targets)]))
    res = {"_eval_hash": config.eval_hash(cfg)}
    if "flip" in ex["suites"]: res["flip"] = {k: ok(corrupt_set(inputs, ver, "flip", k, seed, bursts)) for k in flips}
    if "burst" in ex["suites"]: res["burst"] = {k: ok(corrupt_set(inputs, ver, "burst", k, seed, bursts)) for k in range(bursts["min"], bursts["max"] + 1)}
    if "theory" in ex["suites"]: res["theory"] = {k: L.theory_success(ver, ec, k) for k in flips}
    json.dump(res, open(rdir / "baseline.json", "w"), indent=1)
    runs.update_status(run.exp, run.ts, train_done=True, eval_done=True, eval_hash=res["_eval_hash"])
    print("baseline done", ex["dataset"], "clean", res.get("flip", {}).get(0))
