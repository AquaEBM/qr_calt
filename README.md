# QR-code decoding with Transformers (CALT)

Reimplementation of the QR-code decoding experiments (Tables 1-5, Figs 6-8, App. B/C) with
[CALT](https://hiroshikera.github.io/calt/) (`calt-x>=1.6`, Python 3.12). 43 models + 5 pyzbar baselines, one model per GPU.
Recipe: BART 6+6 layers (d=512, FFN 2048, 8 heads), input bits packed into **4-bit tokens**, char-level targets,
lr 1e-4 (linear decay, 2000 warmup steps), batch 16, 10 epochs, bf16, order-7 reading order.

## Layout
```
config/                  ALL hyper-parameters (edit these, not the code)
  model_bart.yaml  model_classifier.yaml   architecture
  train.yaml                               lr, scheduler, warmup, epochs, batch size, seed, bf16, eval/save cadence, W&B
  corruption.yaml                          4-bit input grouping, data-augmentation ranges (flips 0-20, 3x3 bursts 0-10)
  data.yaml                                split sizes, length filters, dataset definitions, generalization-set settings
  eval.yaml                                evaluation seed, flip/burst ranges, generalization sets, pyzbar rendering
  experiments.yaml                         the 48 experiments (43 models + 5 baselines): dataset, order, damage, suites, overrides
  scheduler.yaml                           GPUs, retries, CPU slots
qrcalt/                  layout.py (QR geometry, orders, corruption, theory) | tokens.py | data.py | training.py | evaluation.py | config.py | runs.py | jobs.py
run.py  run ONE experiment | scheduler.py  job queue + workers | report.py  reports | tests/  geometry, collator and queue tests
queue/                   queue.json + GPU lease files (created by the scheduler)
runs/<exp>/<YYYY-MM-DD_HH-MM>/      checkpoints, final/ model, config.json, status.json, wandb/, wandb_id.txt
results/<exp>/<ts>/                 eval.json (or baseline.json), samples.json, config.json
logs/<exp>/<ts>/run.log             full stdout/stderr of every (re)start of that run;  logs/_scheduler/<ts>/ = scheduler + per-job output
reports/<exp>/<ts>/                 report.md + png per run;   reports/paper/<ts>/ = paper-style tables/figures
```

## Setup
```bash
python3.12 -m venv .venv && source .venv/bin/activate
sudo apt install -y libzbar0
pip install -r requirements.txt            # if CUDA torch is missing: pip install torch --index-url https://download.pytorch.org/whl/cu128
wandb login                                # or set wandb.enabled: false in config/train.yaml
python -m pytest -q tests                  # geometry / theory / collator / queue checks (20 tests)
```

## Data (all sizes/filters in config/data.yaml; ~10 GB)
```bash
python -m qrcalt.data tranco               # downloads the CURRENT Tranco top-1M into data/ (+ tranco_meta.json: date + sha256)
python -m qrcalt.data build all            # 30 datasets; skips current ones, flags stale ones.  (or: build v3_L_m0 for one; --rebuild to overwrite)
python -m qrcalt.data gen                  # 8 generalization sets (English/German/Swahili/shuffle/random/misspelled/leetspeak/no-TLD)
```
Usable = a-z0-9.- only, <=24 chars (<=14 for the v2 L/M/Q/H sets). **All sampling is random and seeded** (`split.seed` in data.yaml; rank order is ignored):
- main datasets: random 1,000 test domains and a random, disjoint 500k train sample, both spread over the whole popularity range;
- auto-mask set: random 500k train sample; test = 1,000 samples per mask drawn from the remaining domains in random order;
- mask classification: random 100k train and 1,000 test domains (disjoint), each rendered with all 8 masks;
- generalization sets: random word pairs (seeded, `generalization.seed`).

Each dataset's `meta.json` records the sampling settings; `run.py` and `scheduler.py submit` refuse datasets built with different ones
(or with the older head/tail splits) - rebuild with `python -m qrcalt.data build <name> --rebuild`.
The Tranco checksum is part of every run's config hash, so a different list is a different run.
`QR_DATA=/path` overrides the data directory.

## Tokenization (before training)
Each dataset is tokenized **once, before training**: bits are reordered, packed into 4-bit tokens and tokenized together with the targets by
CALT's tokenizer, and the ids are stored as `.npy` files in `data/<dataset>/tokenized/v{version}_o{order}_g{group}_{train|test}/`
(~170 MB for a 500k v3 set). Training then reads token ids only and feeds them to CALT's collator through its pre-tokenized path (no tokenizer, no
string handling per batch); the resulting batches are bit-identical to on-the-fly tokenization (tests/test_pretokenize.py).
- Caches are built automatically at the first use (file-locked: concurrent jobs wait for one builder), shared by all experiments with the same
  dataset/order/grouping, and rebuilt automatically when the raw file, the vocabulary or the settings change.
- Pre-build them (e.g. before launching the scheduler): `python -m qrcalt.pretokenize --all` (or `--exp NAME ...`).
- **Data-augmentation runs** corrupt the raw bits differently in every batch, so their *inputs* cannot be tokenized in advance: the cache also stores the raw
  bits, and each batch is corrupted -> reordered -> packed -> mapped to ids by a table lookup (same ids as the tokenizer; tested). Their targets are pre-tokenized.
- Evaluation tokenizes its (seeded, small) corrupted test sets on the fly.

## Running
```bash
python run.py --exp base_v3_m0             # train -> evaluate ONE experiment (CUDA_VISIBLE_DEVICES=<id> picks the GPU)
python run.py --list                       # all runs + status;  --status shows what a launch would do

# queue + workers (single host)
python scheduler.py run --all              # submit everything not yet complete, then work on the queue with the GPUs in config/scheduler.yaml
python scheduler.py submit base_v3_m0 sens_L          # add experiments to the queue at any time, also while workers are running
python scheduler.py worker --gpus 5,6                 # additional worker on other GPUs (a GPU another worker holds is skipped)
python scheduler.py worker --daemon                   # worker that keeps waiting for new submissions instead of exiting when the queue is empty
python scheduler.py status [--all]                    # queue (running/pending/failed...) and GPU leases
python scheduler.py cancel [EXP ...]                  # cancel pending jobs (all pending if no name given)
```
Typical use: `nohup python scheduler.py run --all --daemon > scheduler.log 2>&1 &`, then `submit` more whenever you like.
Priorities (config/experiments.yaml): 1 = core (base, data augmentation, orderings, v2 EC levels, mask classifier), 2 = auto-mask + Table 3 grid,
3 = v2 DA runs; baselines run on CPU.

### Queue semantics
- Jobs run in order of (priority, submission order). Submitting while workers are busy **appends behind the jobs already queued**;
  running jobs are never preempted. `submit --priority 0` jumps ahead of pending jobs (not running ones).
- Running workers pick up new submissions; without `--daemon` a worker exits when nothing is pending or running.
- Submitting an experiment that is already queued/running, or whose config already completed, is skipped (`--force-new` overrides the latter).
- Every GPU is leased exclusively (`queue/gpu_<id>.lock`), so several workers never share a GPU; an experiment can run in only one process at
  a time (`runs/<exp>/.run.lock`), which also protects against a manual `python run.py` on a running experiment (exit code 3).
- A failed job is retried (`retries` in scheduler.yaml) and resumes its unfinished run. Ctrl-C/SIGTERM on a worker stops its jobs, which stay queued
  and resume later. If a worker is killed, its orphaned jobs are re-queued automatically (30 s grace) by `status` or the next worker.
- Queue state lives in `queue/queue.json` (override with `QR_QUEUE_DIR`); logs in `logs/_scheduler/` (worker logs + one output file per job).
- Single host only (the locks are file locks); GPU leases only coordinate schedulers, not unrelated processes.

### How runs are managed (config hash)
Every launch resolves the experiment's configuration and hashes what determines the trained model: model, training
hyper-parameters (lr, schedule, warmup, epochs, batch size, seed, ...), dataset spec, ordering/augmentation settings, Tranco checksum.
Runtime-only settings (workers, eval/save/logging steps, W&B, eval batch size) are excluded.
- same hash, **completed** -> skipped (results kept).  `--force-new` trains again into a new timestamped directory.
- same hash, **not completed** -> that directory is resumed (last checkpoint; same W&B run id); if only evaluation was unfinished, only evaluation runs.
- otherwise -> new run in a directory named by the start time (to the minute; `_2`, `_3` on collisions) under runs/, results/, logs/ (reports/ on demand).
Changing `config/eval.yaml` re-runs only the evaluation of finished runs (same run directory, results overwritten).
Every run stores its resolved config (`runs/.../config.json`, `results/.../config.json`).
`--status` shows what would happen without doing it. W&B files live in `runs/<exp>/<ts>/wandb/` and the W&B run is named `<exp>/<ts>`.

## Training stability, validation and the evaluated model
- `train.n_val` random training samples (seeded) are held out as a **validation set**; in-training evaluation (loss + full generation) runs on it every
  `eval_steps` (5000). The test set is touched once, at the end.
- With `keep_best: true` the best checkpoint by validation success rate (ties: lower loss) is saved to `runs/<exp>/<ts>/best/` and **becomes `final/`**,
  which is what `evaluate.py` and the reports use (`final.json` records the source step). A late collapse of training therefore cannot destroy a good model.
  `early_stopping_patience: N` stops training after N evaluations without improvement (default null = all epochs).
- Optimizer knobs in `config/train.yaml`: `optimizer`, `adam_beta2`, `adam_epsilon`, `max_grad_norm`, `learning_rate`, `lr_scheduler_type`, `warmup_steps`.
  If a run reaches ~100% and then diverges, first try `adam_beta2: 0.98` and/or `adam_epsilon: 1.0e-6`, then a lower `learning_rate` (5e-5);
  each change is a new config hash, i.e. a new run. W&B shows `train/grad_norm` and the learning rate around the collapse.

## Reports
```bash
python report.py list [EXP]                       # runs and completion status
python report.py run base_v3_m0                   # report of the latest completed run -> reports/base_v3_m0/<ts>/report.md (+ png)
python report.py run base_v3_m0 --ts 2026-12-01_10-31   # a specific run
python report.py paper                            # Tables 1-5, Figs 6-8 from the latest completed run of every experiment
python report.py paper --pin base_v3_m0=2026-12-01_10-31 da_flip_v3_m0=2026-12-02_08-00   # pin particular runs
```
- Per-run report: config summary, clean accuracy, flip/burst curves (overlaid with the pyzbar baseline and Theorem 4.1 curve of
  `baseline_<dataset>` when it has been run), DC-vs-ECC curves, generalization table, per-mask table, example predictions.
  Sections appear only for the suites that run was configured with (`suites:` in experiments.yaml).
- Paper report: missing experiments simply leave their table cells as `--` / skip their curves; `sources.json` lists the exact run used
  for each experiment, so a report can be reproduced with `--pin`.
- Reports only read results; they never retrain or re-evaluate. `QR_RESULTS_DIR`, `QR_RUNS_DIR`, `QR_LOGS_DIR`, `QR_REPORTS_DIR`
  and `QR_CONFIG_DIR` environment variables relocate the trees / config directory.

## Notes
- BART parameters beyond those in `model_bart.yaml` (dropout 0.1, GELU, learned positions, tied embeddings) are the Hugging Face
  defaults; CALT's `bart` model does not expose them.
- Evaluation: greedy decoding, exact match; corrupted test sets use the fixed seed in eval.yaml, identical for models and pyzbar.
- Differences from the original paper/code: 4-bit input tokens (the paper's code used BART BPE), lr 1e-4 with warmup, current Tranco list,
  rebuilt generalization word lists (Swahili from a LibreOffice Hunspell list; de/sw words that are also English removed), mask classifier
  = CALT `encoder_classifier` (6 layers) instead of pretrained BART-large.
