# QR-code decoding with Transformers (CALT)

Experiments on learning to decode QR codes with Transformers ([CALT](https://hiroshikera.github.io/calt/)), after Yoda, Kawamoto & Kera,
*Learning Moderately Input-Sensitive Functions: A Case Study in QR Code Decoding*.

Everything is defined per experiment in `config/experiments/<name>/` (model, training, dataset, tests); see **docs/CONFIG.md**. `config/experiments/default/` reproduces the paper's base setup
(v3-L, mask 0, 500k Tranco domains) with the clean, flip, burst, DC/ECC and generalization test portions; copy it to make your own.

## Setup
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # if CUDA torch is missing: pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pytest -q tests
```
Tranco and the wordlists are downloaded automatically on first use (once, into `data/sources/`; `QR_DATA=/path` relocates it).
Datasets are built by the run itself; there is nothing to prepare.

## Running
```bash
python scheduler.py submit default              # build the data, train, save the model, run the test portions
python scheduler.py submit default --no-test    # train only
python scheduler.py worker --gpus 0,0,1,1 [--daemon]        # one job per entry; repeat an id to share a GPU
python scheduler.py status [--all]    |    python scheduler.py cancel [EXP ...]
```
Submitting an experiment again continues what is unchanged: edit `tests.yaml`, re-submit, and only the new / changed test portions run, without retraining. `submit` validates the configuration immediately. Jobs run in (priority, submission order) and read their folder when they start. A failed job is retried and resumes;
re-queuing continues what is unchanged and restarts what changed (see docs/CONFIG.md). Results are plain json in `results/<exp>/`.
Environment: `QR_CONFIG_DIR`, `QR_EXPERIMENTS_DIR`, `QR_OUTPUTS_DIR`, `QR_RESULTS_DIR`, `QR_DATA`, `QR_QUEUE_DIR` relocate the folders.

## Code
`qrcalt/`: `config.py` (loading, inheritance, validation, hashes) | `layout.py` (QR geometry v1-40, corruption) | `sources.py` (Tranco, wordlists, pools) | `targets.py` (target sampling + corruption) |
`render.py` (QR encoding + input corruption) | `builder.py`, `storage.py` (compact datasets) | `tokenization.py`, `tokens.py` (pre-tokenization, vocabulary, mask classifier) |
`training.py`, `testing.py`, `experiment.py` (state, locking) | `jobs.py`, `job.py` + `scheduler.py` (queue).
