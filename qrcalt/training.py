"""Train one model with CALT pipelines (ModelPipeline + TrainerPipeline)."""
from __future__ import annotations

import functools, glob, json, math, os, shutil, uuid

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import TrainerCallback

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


class BestModel(TrainerCallback):
    """Keep the best model by validation success rate (ties: lower eval loss) in best/, optionally stop early.

    HF fires on_evaluate (with the eval loss) *before* CALT runs its generation evaluation, so the loss is remembered here and
    the decision is taken in consider(), which the wrapped evaluate_and_save_generation calls with the fresh success rate."""

    def __init__(self, trainer, best_dir, patience):
        self.trainer, self.dir, self.patience, self.bad, self.loss = trainer, best_dir, patience, 0, 0.0
        self.meta_path = os.path.join(best_dir, "best.json")
        self.best = json.load(open(self.meta_path)) if os.path.exists(self.meta_path) else None   # survives a resume

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        self.loss = (metrics or {}).get("eval_loss", self.loss)

    def consider(self, success, step):
        key = (success, -self.loss)
        if self.best is None or key > tuple(self.best["key"]):
            self.trainer.save_model(self.dir)
            self.best = {"step": step, "key": list(key), "success": success, "eval_loss": self.loss}
            json.dump(self.best, open(self.meta_path, "w"))
            self.bad = 0
            print(f"new best model at step {step}: val success {success:.4f}, loss {self.loss:.4g}", flush=True)
        else:
            self.bad += 1
            if self.patience and self.bad >= self.patience:
                print(f"early stopping: no improvement for {self.bad} evaluations (best step {self.best['step']})", flush=True)
                self.trainer.control.should_training_stop = True


def load_selected_weights(model, directory):
    f = os.path.join(directory, "model.safetensors")
    if os.path.exists(f):
        from safetensors.torch import load_file
        sd = load_file(f)
    else:
        sd = torch.load(os.path.join(directory, "pytorch_model.bin"), map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected: raise RuntimeError(f"unexpected keys when loading {directory}: {unexpected[:5]}")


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
    best_cb = BestModel(tp.trainer, f"{out}/best", tr["early_stopping_patience"]) if tr["keep_best"] else None
    # CALT's in-training evaluation generates up to 512 tokens by default; targets are short. The wrapper also feeds the
    # generation success rate (exact match) to the best-model callback.
    gen = functools.partial(tp.trainer.evaluate_and_save_generation, max_length=tr["eval_generation_max_length"])
    def gen_eval(*a, **k):
        r = gen(*a, **k)
        if best_cb and tp.trainer.eval_dataset is val_ds:        # in-training validation only (not the final test pass)
            best_cb.consider(r, k.get("step", tp.trainer.state.global_step))
        return r
    tp.trainer.evaluate_and_save_generation = gen_eval

    for k in ("adam_beta2", "adam_epsilon"):          # not exposed by CALT's config -> set on the HF TrainingArguments directly
        setattr(tp.trainer.args, k, tr[k])
    print(f"optimizer {tr['optimizer']} beta2 {tp.trainer.args.adam_beta2} eps {tp.trainer.args.adam_epsilon} clip {tp.trainer.args.max_grad_norm}")
    if best_cb: tp.trainer.add_callback(best_cb)

    ckpts = glob.glob(f"{out}/checkpoint-*")
    print("resuming from", max(ckpts, key=lambda p: int(p.rsplit("-", 1)[1])) if ckpts else "scratch")
    tp.train(resume_from_checkpoint=True if ckpts else None)
    if best_cb and best_cb.best:                       # final model = best validation checkpoint, not the (possibly collapsed) last one
        shutil.rmtree(f"{out}/final", ignore_errors=True); shutil.copytree(f"{out}/best", f"{out}/final")
        src = {"source": "best", "step": best_cb.best["step"], "val_success": best_cb.best["success"]}
    else:
        tp.save_model(f"{out}/final"); src = {"source": "last"}
    json.dump(src, open(f"{out}/final.json", "w")); print("final model:", src)
    load_selected_weights(tp.trainer.model, f"{out}/final")      # score the selected model (not the last one) on the test set
    tp.trainer.eval_dataset = test_ds
    acc = tp.trainer.evaluate_and_save_generation(max_length=tr["eval_generation_max_length"])
    json.dump({"exact_match_clean_test": acc, **src}, open(f"{out}/result.json", "w"))
    runs.update_status(run.exp, run.ts, train_done=True)
    print("final exact match:", acc)
