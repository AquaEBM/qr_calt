"""Experiment configuration: folder loading with inheritance, aliases, `for` loops, validation and hashing.

An experiment is a folder  config/experiments/<name>/  with up to five yaml files (see docs/CONFIG.md):
  experiment.yaml  global settings (task, QR version/ec, charset, ...; `extends: <other experiment>`)
  model.yaml  train.yaml  data.yaml (sources, aliases, train + eval portions)  tests.yaml (inference settings + test portions)
`load(name)` returns the fully resolved + validated configuration as a plain, JSON-able dict.
"""
from __future__ import annotations

import copy, hashlib, json, os, re
from pathlib import Path

import yaml

from . import layout as L

ROOT = Path(__file__).resolve().parent.parent
FILES = ("experiment", "model", "train", "data", "tests")
TASKS = ("decode", "classify_mask")
SOURCES = ("tranco", "english", "german", "swahili")
SEGMENTS = ("sample", "fixed", "repeat", "choice")
SEGMENT_KEYS = {"sample": ({"source", "group_id", "seed", "min_length", "max_length"}, ("source",)),
                "repeat": ({"segments", "count_start", "count_end", "seed"}, ("segments", "count_start", "count_end")),
                "choice": ({"options", "weights", "seed"}, ("options",))}
# train.yaml keys that do not change the trained model (excluded from the training hash)
RUNTIME_TRAIN_KEYS = {"eval_batch_size", "num_workers", "eval_steps", "save_steps", "save_total_limit", "logging_steps",
                      "eval_generation_max_length", "build_procs", "wandb"}


class ConfigError(ValueError):
    pass


def config_dir() -> Path: return Path(os.environ.get("QR_CONFIG_DIR", ROOT / "config"))
def experiments_dir() -> Path: return Path(os.environ.get("QR_EXPERIMENTS_DIR", config_dir() / "experiments"))
def outputs_dir() -> Path: return Path(os.environ.get("QR_OUTPUTS_DIR", "outputs"))
def results_dir() -> Path: return Path(os.environ.get("QR_RESULTS_DIR", "results"))
def data_root() -> Path: return Path(os.environ.get("QR_DATA", "data"))
def list_experiments() -> list[str]:
    return sorted(p.name for p in experiments_dir().iterdir() if p.is_dir()) if experiments_dir().exists() else []


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def derive(*parts) -> int:
    """Deterministic 64-bit integer from arbitrary parts (all randomness in the pipeline is derived through this)."""
    return int.from_bytes(hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest(), "big")


# ------------------------------------------------------------------ loading
def deep_merge(base, over):
    """Dicts merge recursively, everything else (lists, scalars, null) is replaced by `over`."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = deep_merge(base[k], v) if k in base else copy.deepcopy(v)
        return out
    return copy.deepcopy(over)


def _read(path: Path):
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def _chain(name: str, seen=()) -> list[str]:
    if name in seen: raise ConfigError(f"experiment inheritance cycle: {' -> '.join([*seen, name])}")
    d = experiments_dir() / name
    if not d.is_dir(): raise ConfigError(f"unknown experiment '{name}' (no folder {d})")
    parent = _read(d / "experiment.yaml").get("extends")
    return (_chain(parent, (*seen, name)) if parent else []) + [name]


def load_raw(name: str) -> dict:
    """Merged raw yaml of an experiment (parents first, the experiment's own files last)."""
    raw = {f: {} for f in FILES}
    for n in _chain(name):
        for f in FILES:
            raw[f] = deep_merge(raw[f], _read(experiments_dir() / n / f"{f}.yaml"))
    raw["experiment"].pop("extends", None)
    return raw


def _drop_nulls(d):
    return {k: v for k, v in (d or {}).items() if v is not None}


# --------------------------------------------------------------- validation
def _keys(d, allowed, path, required=()):
    if not isinstance(d, dict): raise ConfigError(f"{path}: expected a mapping, got {type(d).__name__}")
    for k in d:
        if k not in allowed: raise ConfigError(f"{path}: unknown key '{k}' (allowed: {sorted(allowed)})")
    for k in required:
        if k not in d: raise ConfigError(f"{path}: missing required key '{k}'")


def _int(v, path, lo=None):
    if isinstance(v, bool) or not isinstance(v, int) or (lo is not None and v < lo):
        raise ConfigError(f"{path}: expected an integer" + (f" >= {lo}" if lo is not None else "") + f", got {v!r}")
    return v


def norm_range(v, path, lo=0, allow_all=False):
    """int | [lo, hi] (inclusive) | 'all'  ->  [lo, hi] | 'all'"""
    if allow_all and v == "all": return "all"
    if isinstance(v, list):
        if len(v) != 2: raise ConfigError(f"{path}: a range is [lo, hi], got {v!r}")
        a, b = _int(v[0], path, lo), _int(v[1], path, lo)
        if a > b: raise ConfigError(f"{path}: range lo > hi: {v!r}")
        return [a, b]
    return [_int(v, path, lo)] * 2


def _chars_ok(s, charset, path):
    bad = sorted(set(s) - set(charset))
    if bad: raise ConfigError(f"{path}: characters {bad} are not in the global charset")


def norm_segment(s, path, charset, cap, counter):
    """Normalise one segment: a mapping with exactly one key, sample | fixed | repeat | choice. Every node gets a unique `id`."""
    if not isinstance(s, dict) or len(s) != 1:
        raise ConfigError(f"{path}: a segment is a mapping with exactly one key ({' | '.join(SEGMENTS)})")
    (ty, body), = s.items()
    if ty not in SEGMENTS: raise ConfigError(f"{path}: unknown segment type '{ty}' (choose from {list(SEGMENTS)})")
    nid, p = next(counter), f"{path}.{ty}"
    if ty == "fixed":
        if not isinstance(body, str) or not body: raise ConfigError(f"{p}: expected a non-empty string")
        _chars_ok(body, charset, p)
        return {"type": "fixed", "id": nid, "value": body}
    _keys(body, SEGMENT_KEYS[ty][0], p, SEGMENT_KEYS[ty][1])
    seed = _int(body.get("seed", 0), p + ".seed")
    if ty == "sample":
        if body["source"] not in SOURCES: raise ConfigError(f"{p}.source: one of {list(SOURCES)}, got {body['source']!r}")
        lo, hi = _int(body.get("min_length", 0), p + ".min_length", 0), min(_int(body.get("max_length", cap), p + ".max_length", 0), cap)
        if lo > hi: raise ConfigError(f"{p}: min_length {lo} > max_length {hi} (the QR capacity is {cap})")
        return {"type": "sample", "id": nid, "source": body["source"], "group_id": _int(body.get("group_id", 0), p + ".group_id", 0),
                "seed": seed, "min_length": lo, "max_length": hi}
    if ty == "repeat":
        a, b = _int(body["count_start"], p + ".count_start", 0), _int(body["count_end"], p + ".count_end", 0)
        if a > b: raise ConfigError(f"{p}: count_start {a} > count_end {b}")
        return {"type": "repeat", "id": nid, "seed": seed, "count_start": a, "count_end": b,
                "segments": norm_segments(body["segments"], p + ".segments", charset, cap, counter)}
    opts = body["options"]                                           # choice: each option is a segment or a list of segments
    if not isinstance(opts, list) or not opts: raise ConfigError(f"{p}.options: expected a non-empty list")
    w = body.get("weights")
    if w is not None:
        if not isinstance(w, list) or len(w) != len(opts) or any(isinstance(x, bool) or not isinstance(x, (int, float)) or x < 0 for x in w) or sum(w) <= 0:
            raise ConfigError(f"{p}.weights: expected one non-negative number per option, not all 0")
        w = [float(x) for x in w]
    return {"type": "choice", "id": nid, "seed": seed, "weights": w,
            "options": [norm_segments(o, f"{p}.options[{k}]", charset, cap, counter) for k, o in enumerate(opts)]}


def norm_segments(segs, path, charset, cap, counter):
    if isinstance(segs, dict): segs = [segs]
    if not isinstance(segs, list) or not segs: raise ConfigError(f"{path}: expected a non-empty list of segments")
    return [norm_segment(s, f"{path}[{i}]", charset, cap, counter) for i, s in enumerate(segs)]


def norm_target(t, path, charset, cap):
    import itertools
    return norm_segments(t, path, charset, cap, itertools.count())


def norm_input(i, path):
    _keys(i, {"mask"}, path)
    m = i.get("mask", "penalty")
    if m in ("penalty", "uniform"): return {"mask": m}
    if isinstance(m, int) and not isinstance(m, bool): m = [m]
    if isinstance(m, list) and m: vals, w = [int(x) for x in m], None
    elif isinstance(m, dict) and m:
        vals, w = [int(k) for k in m], [float(x) for x in m.values()]
        if any(x < 0 for x in w) or sum(w) <= 0: raise ConfigError(f"{path}.mask: weights must be >= 0 and not all 0")
    else:
        raise ConfigError(f"{path}.mask: expected 0-7, a list, a {{mask: weight}} mapping, 'uniform' or 'penalty', got {m!r}")
    if any(not 0 <= x <= 7 for x in vals): raise ConfigError(f"{path}.mask: masks are 0-7")
    return {"mask": {"values": vals, "weights": w}}


def norm_target_corruption(steps, path, charset):
    if not isinstance(steps, list): raise ConfigError(f"{path}: expected a list of steps")
    out = []
    for i, s in enumerate(steps):
        p = f"{path}[{i}]"
        _keys(s, {"type", "count", "per", "tokens", "protect", "alphabet", "map", "prob", "min_one"}, p, ("type",))
        ty = s["type"]
        base = {"type": ty, "protect": str(s.get("protect", "")), "tokens": s.get("tokens")}
        if base["tokens"] is not None and (not isinstance(base["tokens"], list) or any(not isinstance(x, int) for x in base["tokens"])):
            raise ConfigError(f"{p}.tokens: expected a list of token indices")
        if ty in ("shuffle", "change"):
            base["count"] = norm_range(s.get("count"), p + ".count", 0, allow_all=True)
            base["per"] = s.get("per", "string")
            if base["per"] not in ("string", "token"): raise ConfigError(f"{p}.per: 'string' or 'token'")
            if ty == "change":
                alpha = s.get("alphabet", "".join(c for c in charset if c not in base["protect"]))
                _chars_ok(alpha, charset, p + ".alphabet"); base["alphabet"] = "".join(dict.fromkeys(alpha))
        elif ty == "remap":
            m = s.get("map")
            if not isinstance(m, dict) or not m: raise ConfigError(f"{p}.map: expected a {{char: replacement}} mapping")
            for k, v in m.items():
                if len(str(k)) != 1: raise ConfigError(f"{p}.map: keys are single characters")
                _chars_ok(str(v), charset, p + ".map")
            base["map"] = {str(k): str(v) for k, v in m.items()}
            base["prob"] = float(s.get("prob", 0.5)); base["min_one"] = bool(s.get("min_one", True))
        else:
            raise ConfigError(f"{p}.type: 'shuffle', 'change' or 'remap', got {ty!r}")
        out.append(base)
    return out


def norm_input_corruption(steps, path):
    if not isinstance(steps, list): raise ConfigError(f"{path}: expected a list of steps")
    out = []
    for i, s in enumerate(steps):
        p = f"{path}[{i}]"
        _keys(s, {"type", "count", "region", "size", "mode", "overlap"}, p, ("type", "count"))
        region = s.get("region", "encoding")
        if region not in L.REGIONS: raise ConfigError(f"{p}.region: one of {list(L.REGIONS)}")
        o = {"type": s["type"], "count": norm_range(s["count"], p + ".count", 0), "region": region}
        if s["type"] == "burst":
            size = s.get("size", 3)
            o["size"] = [_int(x, p + ".size", 1) for x in size] if isinstance(size, list) and len(size) == 2 else [_int(size, p + ".size", 1)] * 2
            o["mode"] = s.get("mode", "force1")
            if o["mode"] not in ("force1", "force0", "flip"): raise ConfigError(f"{p}.mode: force1 | force0 | flip")
            o["overlap"] = bool(s.get("overlap", False))
        elif s["type"] != "flip":
            raise ConfigError(f"{p}.type: 'flip' or 'burst', got {s['type']!r}")
        out.append(o)
    return out


# ------------------------------------------------------------ chunks / for
def _subst(v, env):
    if isinstance(v, str):
        m = re.fullmatch(r"\$\{(\w+)\}", v)
        if m and m.group(1) in env: return env[m.group(1)]
        return re.sub(r"\$\{(\w+)\}", lambda m: str(env.get(m.group(1), m.group(0))), v)
    if isinstance(v, list): return [_subst(x, env) for x in v]
    if isinstance(v, dict): return {k: _subst(x, env) for k, x in v.items()}
    return v


def _loop_values(spec, path):
    if isinstance(spec, list): return spec
    if isinstance(spec, dict) and set(spec) == {"range"} and isinstance(spec["range"], list) and len(spec["range"]) in (2, 3):
        a, b, *st = spec["range"]; return list(range(a, b + 1, st[0] if st else 1))
    raise ConfigError(f"{path}: loop values are a list or {{range: [lo, hi(, step)]}} (inclusive)")


def expand_chunks(chunks, path):
    if not isinstance(chunks, list): raise ConfigError(f"{path}: expected a list of chunks")
    out = []
    for i, c in enumerate(chunks):
        if isinstance(c, dict) and "for" in c:
            loop = c["for"]
            if not isinstance(loop, dict) or len(loop) != 1: raise ConfigError(f"{path}[{i}].for: a single variable, e.g. for: {{k: [0, 1, 2]}}")
            (var, spec), = loop.items()
            body = {k: v for k, v in c.items() if k != "for"}
            out += [_subst(body, {var: val}) for val in _loop_values(spec, f"{path}[{i}].for.{var}")]
        else:
            out.append(c)
    return out


def resolve_chunks(chunks, aliases, charset, cap, path):
    out = []
    for i, c in enumerate(expand_chunks(chunks, path)):
        p = f"{path}[{i}]"
        _keys(c, {"name", "input", "target", "input_corruption", "target_corruption", "count"}, p, ("input", "target", "count"))
        def get(kind, v):
            if isinstance(v, str):
                if v not in aliases[kind]: raise ConfigError(f"{p}.{kind}: unknown alias '{v}' (defined: {sorted(aliases[kind])})")
                return aliases[kind][v]
            return v
        out.append({"name": str(c.get("name", f"chunk{i}")), "count": _int(c["count"], p + ".count", 1),
                    "input": norm_input(get("input", c["input"]), p + ".input"),
                    "target": norm_target(get("target", c["target"]), p + ".target", charset, cap),
                    "input_corruption": norm_input_corruption(get("input_corruption", c.get("input_corruption")), p + ".input_corruption") if c.get("input_corruption") is not None else [],
                    "target_corruption": norm_target_corruption(get("target_corruption", c.get("target_corruption")), p + ".target_corruption", charset) if c.get("target_corruption") is not None else []})
    names = [c["name"] for c in out]
    if len(set(names)) != len(names): raise ConfigError(f"{path}: chunk names must be unique (got {names})")
    return out


# --------------------------------------------------------------------- load
def max_sequence_length(version: int, group: int, cap: int) -> int:
    """Encoder: ceil(size^2 / group) + <s> + </s>; decoder: longest possible target + specials."""
    n = L.size_of(version)
    return max(-(-n * n // group) + 2, cap + 2)


def load(name: str) -> dict:
    raw = load_raw(name)
    ex, data, tests = raw["experiment"], raw["data"], raw["tests"]
    _keys(ex, {"task", "qr", "charset", "data_seed", "max_retries", "reading_order", "input_group_bits"}, "experiment.yaml")
    task = ex.get("task", "decode")
    if task not in TASKS: raise ConfigError(f"experiment.yaml: task must be one of {TASKS}")
    qr = ex.get("qr") or {}
    _keys(qr, {"version", "ec"}, "experiment.yaml: qr")
    version, ec = _int(qr.get("version", 3), "qr.version", 1), qr.get("ec", "L")
    if version > 40: raise ConfigError("qr.version must be 1-40")
    if ec not in L.EC_CODE: raise ConfigError("qr.ec must be one of L, M, Q, H")
    charset = "".join(dict.fromkeys(str(ex.get("charset", "abcdefghijklmnopqrstuvwxyz0123456789.-_"))))
    if not charset or any(not (33 <= ord(c) <= 126) for c in charset):
        raise ConfigError("charset must be non-empty printable ASCII without spaces")
    order, group = _int(ex.get("reading_order", 7), "reading_order", 0), _int(ex.get("input_group_bits", 4), "input_group_bits", 1)
    if order > 7 or group > 12: raise ConfigError("reading_order is 0-7, input_group_bits 1-12")
    cap = L.capacity(version, ec)
    tr = raw["train"]
    wr = tr.get("warmup_ratio", 0.05)
    if isinstance(wr, bool) or not isinstance(wr, (int, float)) or not 0 <= wr <= 1: raise ConfigError(f"train.yaml: warmup_ratio must be between 0 and 1, got {wr!r}")

    _keys(data, {"sources", "aliases", "train", "eval"}, "data.yaml", ("train", "eval"))
    src = deep_merge({"tranco": {"url": "https://tranco-list.eu/top-1m.csv.zip"},
                      "wordlists": {"top_n": 60000, "swahili_url": "https://raw.githubusercontent.com/LibreOffice/dictionaries/master/sw_TZ/sw_TZ.dic"}},
                     data.get("sources") or {})
    aliases = {k: _drop_nulls((data.get("aliases") or {}).get(k)) for k in ("input", "target", "input_corruption", "target_corruption")}
    for k in (data.get("aliases") or {}):
        if k not in aliases: raise ConfigError(f"data.yaml: aliases.{k}: unknown alias kind (input | target | input_corruption | target_corruption)")
    train = resolve_chunks(data["train"], aliases, charset, cap, "data.yaml: train")
    evalp = resolve_chunks(data["eval"], aliases, charset, cap, "data.yaml: eval")
    if not train or not evalp: raise ConfigError("data.yaml: 'train' and 'eval' need at least one chunk")

    _keys(tests, {"batch_size", "max_new_tokens", "portions"}, "tests.yaml")
    portions = {n: resolve_chunks(c, aliases, charset, cap, f"tests.yaml: portions.{n}") for n, c in _drop_nulls(tests.get("portions")).items()}
    for n in portions:
        if not re.fullmatch(r"[\w.\-]+", n): raise ConfigError(f"tests.yaml: portion name '{n}' may only contain letters, digits, _ . -")
    inference = {"batch_size": _int(tests.get("batch_size", 100), "tests.yaml: batch_size", 1),
                 "max_new_tokens": tests.get("max_new_tokens")}

    cfg = {"name": name, "task": task, "qr": {"version": version, "ec": ec}, "charset": charset, "cap": cap,
           "data_seed": _int(ex.get("data_seed", 0), "data_seed"), "max_retries": _int(ex.get("max_retries", 20), "max_retries", 0),
           "reading_order": order, "input_group_bits": group, "model": raw["model"], "train": raw["train"],
           "inference": inference, "sources": src, "portions": {"train": train, "eval": evalp, "test": portions}}
    cfg["max_sequence_length"] = max_sequence_length(version, group, cap)
    g = {k: cfg[k] for k in ("task", "qr", "charset", "data_seed", "max_retries", "sources")}
    data_h = digest({"g": g, "train": train, "eval": evalp})
    cfg["hashes"] = {"data": data_h,
                     "train": digest({"data": data_h, "model": cfg["model"], "order": order, "group": group,
                                      "train": {k: v for k, v in cfg["train"].items() if k not in RUNTIME_TRAIN_KEYS}}),
                     "test": {n: digest({"g": g, "data": data_h, "chunks": c}) for n, c in portions.items()}}
    return cfg


def load_scheduler() -> dict:
    p = config_dir() / "scheduler.yaml"
    return {"gpus": [0], "retries": 2, "poll_seconds": 10, **((yaml.safe_load(p.read_text()) or {}) if p.exists() else {})}
