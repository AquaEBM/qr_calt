"""Config loading, per-experiment resolution and hashing. All hyper-parameters live in config/*.yaml."""
from __future__ import annotations

import copy, hashlib, json, os
from pathlib import Path
from . import layout as L

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent

# keys that only affect speed/logging/checkpoint cadence, not the trained model -> excluded from the config hash
RUNTIME_TRAIN_KEYS = {"test_batch_size", "num_workers", "eval_steps", "save_steps", "save_total_limit",
                      "logging_steps", "eval_generation_max_length", "wandb"}


def config_dir() -> Path:
    return Path(os.environ.get("QR_CONFIG_DIR", ROOT / "config"))


def load(name: str) -> dict:
    return OmegaConf.to_container(OmegaConf.load(config_dir() / f"{name}.yaml"), resolve=True)


def data_root() -> str:
    return os.environ.get("QR_DATA", load("data").get("root", "data"))


def experiments() -> dict:
    return load("experiments")


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def tranco_sha() -> str | None:
    p = Path(data_root()) / "tranco_meta.json"
    return json.load(open(p)).get("sha256") if p.exists() else None


def resolve(name: str) -> dict:
    """Fully resolved configuration of one experiment (what gets stored next to every run)."""
    ex = experiments()
    if name not in ex:
        raise KeyError(f"unknown experiment {name!r}; see config/experiments.yaml")
    e = ex[name]
    data = load("data")
    cfg = {
        "name": name,
        "kind": e["kind"],
        "experiment": {k: e.get(k) for k in ("dataset", "version", "ec", "order", "damage", "task", "suites", "paper", "priority")},
        "data": {"spec": data["datasets"][e["dataset"]], "split": data["split"],
                 "auto_mask": data["auto_mask"], "mask_classification": data["mask_classification"],
                 "filters": data["filters"]},
        "eval": load("eval"),
    }
    if e["kind"] == "model":
        cfg["corruption"] = load("corruption")
        cfg["model"] = load(e["model"])
        # positions = longest sequence (encoder input; targets are shorter), derived from the QR version
        cfg["model"]["max_sequence_length"] = max(L.input_length(e["version"], cfg["corruption"]["input_group_bits"]),
                                                data["datasets"][e["dataset"]]["maxlen"] + 2)
        cfg["train"] = _merge(load("train"), e.get("train", {}))
    return cfg


def _data_payload(cfg) -> dict:
    d, spec = cfg["data"], cfg["data"]["spec"]
    p = {"spec": spec, "filters": d["filters"], "tranco_sha256": tranco_sha()}
    if spec["kind"] == "main": p["split"] = d["split"]
    elif spec["kind"] == "auto": p["split"] = {"n_train": d["split"]["n_train"], "seed": d["split"]["seed"], "selection": d["split"]["selection"]}; p["auto"] = d["auto_mask"]
    else: p["maskcls"] = {**d["mask_classification"], "seed": d["split"]["seed"], "selection": d["split"]["selection"]}
    return p


def config_hash(cfg: dict) -> str:
    """Hash of everything that determines the trained model (or, for baselines, the baseline numbers)."""
    ex = cfg["experiment"]
    payload = {"kind": cfg["kind"], "experiment": {k: ex[k] for k in ("dataset", "version", "ec", "order", "damage", "task")},
               "data": _data_payload(cfg)}
    if cfg["kind"] == "model":
        payload["model"] = cfg["model"]
        payload["train"] = {k: v for k, v in cfg["train"].items() if k not in RUNTIME_TRAIN_KEYS}
        corr = {"input_group_bits": cfg["corruption"]["input_group_bits"]}
        if ex["damage"]:
            corr["augmentation"] = cfg["corruption"]["augmentation"]
        payload["corruption"] = corr
    return digest(payload)


def eval_hash(cfg: dict) -> str:
    return digest({"eval": cfg["eval"], "suites": cfg["experiment"]["suites"]})
