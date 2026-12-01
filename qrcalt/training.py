"""Train one model with CALT pipelines (ModelPipeline + TrainerPipeline)."""
from __future__ import annotations

import functools, glob, json, math, os, uuid

import torch
from omegaconf import OmegaConf

from calt.models import ModelPipeline
from calt.trainer import TrainerPipeline

from . import config, runs
from .tokens import QRCollator, QRDataset, build_tokenizer


def _wandb_id(run: runs.Run) -> str:
    p = run.dir("runs") / "wandb_id.txt"
    if not p.exists():
        p.write_text(uuid.uuid4().hex[:8])
    return p.read_text().strip()


def train(cfg: dict, run: runs.Run) -> None:
    ex, tr = cfg["experiment"], cfg["train"]
    out = str(run.dir("runs"))
    group = cfg["corruption"]["input_group_bits"]
    droot = os.path.join(config.data_root(), ex["dataset"])

    torch.backends.cuda.matmul.allow_tf32 = bool(tr["tf32"])
    tok = build_tokenizer(group)
    train_ds = QRDataset.from_file(f"{droot}/train_raw.txt", None, augment=True)
    test_ds = QRDataset.from_file(f"{droot}/test_raw.txt", None, augment=False)
    collator = QRCollator(tok, ex["version"], ex["order"], group, damage=ex["damage"],
                          augmentation=cfg["corruption"]["augmentation"], seed=tr["seed"])
    io_dict = {"train_dataset": train_ds, "test_dataset": test_ds, "tokenizer": tok, "data_collator": collator}
    total_steps = math.ceil(len(train_ds) / tr["batch_size"]) * tr["num_train_epochs"]
    warmup_ratio = min(1.0, tr["warmup_steps"] / total_steps)
    print(f"train {len(train_ds)} test {len(test_ds)} vocab {len(tok)} steps {total_steps} warmup_ratio {warmup_ratio:.5f}")

    wb = tr["wandb"]
    if wb["enabled"]:    # keep W&B files inside the run directory and resume the same W&B run after an interruption
        os.environ.update(WANDB_DIR=out, WANDB_RUN_ID=_wandb_id(run), WANDB_RESUME="allow")
    ctrain = OmegaConf.create({
        "save_dir": out, "num_train_epochs": tr["num_train_epochs"], "learning_rate": tr["learning_rate"],
        "lr_scheduler_type": tr["lr_scheduler_type"], "warmup_ratio": warmup_ratio, "weight_decay": tr["weight_decay"],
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

    ckpts = glob.glob(f"{out}/checkpoint-*")
    print("resuming from", max(ckpts, key=lambda p: int(p.rsplit("-", 1)[1])) if ckpts else "scratch")
    tp.train(resume_from_checkpoint=True if ckpts else None)
    tp.save_model(f"{out}/final")
    acc = tp.trainer.evaluate_and_save_generation(max_length=tr["eval_generation_max_length"])
    json.dump({"exact_match_clean_test": acc}, open(f"{out}/result.json", "w"))
    runs.update_status(run.exp, run.ts, train_done=True)
    print("final exact match:", acc)
