"""Train one model with CALT pipelines (ModelPipeline + TrainerPipeline)."""
from __future__ import annotations

import functools, glob, json, math, os, uuid

import numpy as np
import torch
from omegaconf import OmegaConf

from calt.models import ModelPipeline
from calt.trainer import TrainerPipeline

from . import config, runs
from .pretokenize import PretokCollator, PretokDataset, ensure_tokenized
from .tokens import build_tokenizer


def _wandb_id(run: runs.Run) -> str:
    p = run.dir("runs") / "wandb_id.txt"
    if not p.exists():
        p.write_text(uuid.uuid4().hex[:8])
    return p.read_text().strip()


def train(cfg: dict, run: runs.Run) -> None:
    ex, tr = cfg["experiment"], cfg["train"]
    out = str(run.dir("runs"))
    group = cfg["corruption"]["input_group_bits"]

    torch.backends.cuda.matmul.allow_tf32 = bool(tr["tf32"])
    tok = build_tokenizer(group)
    # tokenization happens before training (cached on disk, see qrcalt/pretokenize.py); training only reads token ids
    dtr = ensure_tokenized(ex["dataset"], "train", ex["version"], ex["order"], group)
    dte = ensure_tokenized(ex["dataset"], "test", ex["version"], ex["order"], group)
    full = PretokDataset(dtr, use_bits=bool(ex["damage"]), augment=True)      # DA runs corrupt the raw bits per batch
    # validation = n_val random training samples held out of training (seeded, so identical after a resume)
    vidx = np.random.default_rng(tr["seed"]).choice(len(full), size=tr["n_val"], replace=False)
    tidx = np.setdiff1d(np.arange(len(full)), vidx)
    train_ds, val_ds = full.subset(tidx), full.subset(vidx, use_bits=False, augment=False)
    test_ds = PretokDataset(dte)
    if tr["n_val"] > 0:   # monitoring set = n_val random training samples held out of training (seeded, identical after a resume)
        vidx = np.random.default_rng(tr["seed"]).choice(len(full), size=tr["n_val"], replace=False)
        train_ds, val_ds = full.subset(np.setdiff1d(np.arange(len(full)), vidx)), full.subset(vidx, use_bits=False, augment=False)
    else:                 # no held-out set: monitor on the test set (nothing is selected on it)
        train_ds, val_ds = full, test_ds
    collator = PretokCollator(tok, ex["version"], ex["order"], group, damage=ex["damage"],
                              augmentation=cfg["corruption"]["augmentation"], seed=tr["seed"])
    io_dict = {"train_dataset": train_ds, "test_dataset": val_ds, "tokenizer": tok, "data_collator": collator}
    total_steps = math.ceil(len(train_ds) / tr["batch_size"]) * tr["num_train_epochs"]
    warmup_ratio = min(1.0, tr["warmup_steps"] / total_steps)
    print(f"train {len(train_ds)} val {len(val_ds)} test {len(test_ds)} vocab {len(tok)} steps {total_steps} warmup_ratio {warmup_ratio:.5f}")

    wb = tr["wandb"]
    if wb["enabled"]:    # keep W&B files inside the run directory and resume the same W&B run after an interruption
        os.environ.update(WANDB_DIR=out, WANDB_RUN_ID=_wandb_id(run), WANDB_RESUME="allow")
    ctrain = OmegaConf.create({
        "save_dir": out, "num_train_epochs": tr["num_train_epochs"], "learning_rate": tr["learning_rate"],
        "lr_scheduler_type": tr["lr_scheduler_type"], "warmup_ratio": warmup_ratio, "weight_decay": tr["weight_decay"],
        "optimizer": tr["optimizer"], "max_grad_norm": tr["max_grad_norm"],
        "batch_size": tr["batch_size"], "test_batch_size": tr["test_batch_size"], "seed": tr["seed"],
        "num_workers": tr["num_workers"], "eval_strategy": "steps", "eval_steps": tr["eval_steps"],
        "save_steps": tr["save_steps"], "save_total_limit": tr["save_total_limit"], "logging_steps": tr["logging_steps"],
        "dataloader_pin_memory": torch.cuda.is_available(),
        "wandb": {"project": wb.get("project"), "group": ex.get("paper") or "misc",
                  "name": f"{run.exp}/{run.ts}", "no_wandb": not wb["enabled"]}})

    model = ModelPipeline.from_io_dict(OmegaConf.create(cfg["model"]), io_dict).build()
    print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6)
    if tr["bf16"] and torch.cuda.is_available():
        orig = model.forward
        def fwd(*a, **k):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return orig(*a, **k)
        model.forward = fwd

    tp = TrainerPipeline.from_io_dict(ctrain, model, io_dict).build()
    # CALT's in-training evaluation generates up to 512 tokens by default; targets are short
    tp.trainer.evaluate_and_save_generation = functools.partial(
        tp.trainer.evaluate_and_save_generation, max_length=tr["eval_generation_max_length"])
    for k in ("adam_beta1", "adam_beta2", "adam_epsilon"):   # not exposed by CALT's config -> set on the HF TrainingArguments directly
        setattr(tp.trainer.args, k, tr[k])
    a_ = tp.trainer.args
    print(f"optimizer {tr['optimizer']} betas ({a_.adam_beta1}, {a_.adam_beta2}) eps {a_.adam_epsilon} wd {a_.weight_decay} clip {a_.max_grad_norm}")

    ckpts = glob.glob(f"{out}/checkpoint-*")
    print("resuming from", max(ckpts, key=lambda p: int(p.rsplit("-", 1)[1])) if ckpts else "scratch")
    tp.train(resume_from_checkpoint=True if ckpts else None)
    tp.save_model(f"{out}/final")                                  # the model of the last step is the one that gets evaluated
    tp.trainer.eval_dataset = test_ds                              # final accuracy on the test set
    acc = tp.trainer.evaluate_and_save_generation(max_length=tr["eval_generation_max_length"])
    json.dump({"exact_match_clean_test": acc}, open(f"{out}/result.json", "w"))
    runs.update_status(run.exp, run.ts, train_done=True)
    print("final exact match:", acc)
