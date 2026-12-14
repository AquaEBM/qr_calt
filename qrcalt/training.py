"""Training: pre-tokenize the train / eval portions, build the model, train in one go, save `final/`."""
from __future__ import annotations

import functools, glob, json, math, os, uuid

import numpy as np
import torch

from . import builder, tokens
from .experiment import out_dir
from .tokenization import ensure_tokenized

DEFAULTS = {"learning_rate": 1e-4, "lr_scheduler_type": "linear", "warmup_ratio": 0.05, "weight_decay": 0.0, "optimizer": "adamw_torch_fused",
            "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8, "max_grad_norm": 1.0, "batch_size": 16, "num_train_epochs": 10,
            "seed": 42, "bf16": True, "tf32": True, "eval_batch_size": 100, "num_workers": 4, "eval_steps": 5000, "save_steps": 5000,
            "save_total_limit": 1, "logging_steps": 200, "eval_generation_max_length": None, "wandb": {"enabled": False}}


def datasets(cfg: dict, tok, ids):
    out = {}
    for p in ("train", "eval"):
        pd = builder.portion_dir(cfg["name"], p)
        por = ensure_tokenized(cfg, p, pd, out_dir(cfg["name"]) / "tokenized" / p, ids)
        out[p] = tokens.TokDataset(out_dir(cfg["name"]) / "tokenized" / p, cfg["task"], por.masks)
    return out


def _wandb(cfg, tr, out):
    wb = tr.get("wandb") or {}
    if not wb.get("enabled"): return False
    try: import wandb  # noqa: F401
    except ImportError:
        print("wandb is enabled in train.yaml but not installed: continuing without it"); return False
    p = out_dir(cfg["name"]) / "wandb_id.txt"
    if not p.exists(): p.write_text(uuid.uuid4().hex[:8])
    os.environ.update(WANDB_DIR=str(out), WANDB_RUN_ID=p.read_text().strip(), WANDB_RESUME="allow", WANDB_PROJECT=str(wb.get("project") or "qr-calt"),
                      WANDB_MODE=str(wb.get("mode") or "online"))      # live sync by default
    return True


def train(cfg: dict) -> None:
    tr = {**DEFAULTS, **cfg["train"]}
    out = out_dir(cfg["name"]) / "train"; out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = bool(tr["tf32"])
    tok = tokens.build_tokenizer(cfg["charset"], cfg["input_group_bits"]); ids = tokens.token_ids(tok, cfg["charset"], cfg["input_group_bits"])
    ds = datasets(cfg, tok, ids)
    use_wb = _wandb(cfg, tr, out)
    steps = math.ceil(len(ds["train"]) / tr["batch_size"]) * tr["num_train_epochs"]
    print(f"train {len(ds['train'])} eval {len(ds['eval'])} vocab {len(tok)} steps {steps} max_sequence_length {cfg['max_sequence_length']}", flush=True)
    (_train_decode if cfg["task"] == "decode" else _train_classify)(cfg, tr, out, tok, ds, steps, use_wb)


def _resume(out): return glob.glob(f"{out}/checkpoint-*")


def _train_decode(cfg, tr, out, tok, ds, steps, use_wb):
    from calt.io.base import StandardDataCollator
    from calt.models import ModelPipeline
    from calt.trainer import TrainerPipeline
    from omegaconf import OmegaConf
    io = {"train_dataset": ds["train"], "test_dataset": ds["eval"], "tokenizer": tok, "data_collator": StandardDataCollator(tok)}
    ctrain = OmegaConf.create({
        "save_dir": str(out), "num_train_epochs": tr["num_train_epochs"], "learning_rate": tr["learning_rate"],
        "lr_scheduler_type": tr["lr_scheduler_type"], "warmup_ratio": tr["warmup_ratio"], "weight_decay": tr["weight_decay"],
        "optimizer": tr["optimizer"], "max_grad_norm": tr["max_grad_norm"], "batch_size": tr["batch_size"], "test_batch_size": tr["eval_batch_size"],
        "seed": tr["seed"], "num_workers": tr["num_workers"], "eval_strategy": "steps", "eval_steps": tr["eval_steps"], "save_steps": tr["save_steps"],
        "save_total_limit": tr["save_total_limit"], "logging_steps": tr["logging_steps"], "dataloader_pin_memory": torch.cuda.is_available(),
        "wandb": {"project": (tr["wandb"] or {}).get("project"), "group": cfg["name"], "name": cfg["name"], "no_wandb": not use_wb}})
    model = ModelPipeline.from_io_dict(OmegaConf.create({"model_type": "bart", **cfg["model"], "max_sequence_length": cfg["max_sequence_length"]}), io).build()
    print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)
    if tr["bf16"] and torch.cuda.is_available():
        orig = model.forward
        def fwd(*a, **k):
            with torch.autocast("cuda", dtype=torch.bfloat16): return orig(*a, **k)
        model.forward = fwd
    tp = TrainerPipeline.from_io_dict(ctrain, model, io).build()
    gen_len = tr["eval_generation_max_length"] or cfg["cap"] + 2
    tp.trainer.evaluate_and_save_generation = functools.partial(tp.trainer.evaluate_and_save_generation, max_length=gen_len)
    for k in ("adam_beta1", "adam_beta2", "adam_epsilon"): setattr(tp.trainer.args, k, tr[k])
    ck = _resume(out); print("resuming from", max(ck, key=lambda p: int(p.rsplit("-", 1)[1])) if ck else "scratch", flush=True)
    tp.train(resume_from_checkpoint=True if ck else None)
    tp.save_model(f"{out}/final")
    print("final eval exact match:", tp.trainer.evaluate_and_save_generation(max_length=gen_len), flush=True)


def _train_classify(cfg, tr, out, tok, ds, steps, use_wb):
    from transformers import Trainer, TrainingArguments
    m = cfg["model"]
    model = tokens.MaskClassifier(tokens.MaskClassifierConfig(
        vocab_size=len(tok), d_model=m["d_model"], num_layers=m["num_encoder_layers"], heads=m["num_encoder_heads"], ffn=m["encoder_ffn_dim"],
        max_len=cfg["max_sequence_length"], pad_token_id=tok.pad_token_id))
    print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)
    args = TrainingArguments(
        output_dir=str(out), num_train_epochs=tr["num_train_epochs"], per_device_train_batch_size=tr["batch_size"],
        per_device_eval_batch_size=tr["eval_batch_size"], learning_rate=tr["learning_rate"], lr_scheduler_type=tr["lr_scheduler_type"],
        warmup_steps=int(round(tr["warmup_ratio"] * steps)), weight_decay=tr["weight_decay"], optim=tr["optimizer"], adam_beta1=tr["adam_beta1"], adam_beta2=tr["adam_beta2"],
        adam_epsilon=tr["adam_epsilon"], max_grad_norm=tr["max_grad_norm"], bf16=bool(tr["bf16"]) and torch.cuda.is_available(), seed=tr["seed"],
        eval_strategy="steps", eval_steps=tr["eval_steps"], save_steps=tr["save_steps"], save_total_limit=tr["save_total_limit"],
        logging_steps=tr["logging_steps"], dataloader_num_workers=tr["num_workers"], remove_unused_columns=False, label_names=["labels"],
        report_to="wandb" if use_wb else "none", run_name=cfg["name"])
    acc = lambda p: {"accuracy": float((np.argmax(p.predictions, -1) == p.label_ids).mean())}
    t = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["eval"], data_collator=tokens.classify_collator, compute_metrics=acc)
    ck = _resume(out); print("resuming from", max(ck, key=lambda p: int(p.rsplit("-", 1)[1])) if ck else "scratch", flush=True)
    t.train(resume_from_checkpoint=True if ck else None)
    t.save_model(f"{out}/final")
    print("final eval accuracy:", t.evaluate()["eval_accuracy"], flush=True)
