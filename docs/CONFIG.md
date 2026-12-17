# Experiment configuration

An experiment is a folder `config/experiments/<name>/` (`config/` also holds the global `scheduler.yaml`). You queue it by its folder name (`python scheduler.py submit <name>`).
Copy `config/experiments/default/`, tweak it, queue it. Files (all optional in a child folder, see *Inheritance*):

| file | content |
|---|---|
| `experiment.yaml` | global settings: task, QR version / error correction, charset, seeds, reading order |
| `model.yaml` | architecture |
| `train.yaml` | optimisation, scheduling, logging / checkpoint cadence, optional W&B |
| `data.yaml` | text sources, **aliases**, the **train** and **eval** portions |
| `tests.yaml` | inference settings and the **test** portions |

Terms: **train** = data the model is trained on, **eval** = data used to monitor the model during training, **test** = data of the
post-training benchmarks (any number of named portions). A **portion** is a list of **chunks**; a chunk = input + target (+ optional corruptions) + count.

## Inheritance
`experiment.yaml: extends: other_experiment` makes the folder start from the parent's files (chains work). Per file, mappings are merged
key by key, **lists and scalars are replaced**, and `null` removes a key (e.g. `portions: {flip: null}` drops that test portion; `aliases.target.x: null` drops an alias).
A child only needs the files / keys it changes.

The repository's `default` folder is a shared base and is excluded from `python scheduler.py submit --all`.

## experiment.yaml
| key | default | meaning |
|---|---|---|
| `task` | `decode` | `decode`: BART predicts the text. `classify_mask`: an encoder-only classifier with exactly 8 outputs predicts the mask pattern (the text is only what gets encoded; its charset needs no digits) |
| `qr.version`, `qr.ec` | 3, L | 1-40, L/M/Q/H. Fixed for the whole dataset. Together they set the maximum target length (byte-mode capacity) |
| `charset` | `a-z0-9.-_` | every character a target may contain (printable ASCII, no space). It is the output vocabulary. Wordlists / Tranco entries with other characters are removed from the pools; random / fixed segments using other characters are a config error |
| `data_seed` | 0 | seed of the random mask choice and of the target / input corruptions |
| `max_retries` | 20 | a target longer than the QR capacity is re-generated up to this many times per sample, then clipped (counted in the log / meta) |
| `reading_order` | 7 | 0-7, how the 2-D code is linearised |
| `input_group_bits` | 4 | bits per input token |

`max_sequence_length` is derived (`max(ceil(size²/group)+2, capacity+2)`), never configured.

## model.yaml / train.yaml
`model.yaml`: `num_encoder_layers, num_encoder_heads, num_decoder_layers, num_decoder_heads, d_model, encoder_ffn_dim, decoder_ffn_dim`
(decoder keys are ignored by the classifier). Other BART settings are the Hugging Face defaults.

`train.yaml`: `learning_rate, lr_scheduler_type (decode: linear|constant), warmup_ratio (0-1, fraction of the total steps), weight_decay, optimizer, adam_beta1/2, adam_epsilon, max_grad_norm, batch_size, num_train_epochs, seed, bf16, tf32`.
Runtime-only keys (changing them never restarts training): `eval_batch_size, num_workers, eval_steps, save_steps, save_total_limit, logging_steps, eval_generation_max_length (null = capacity+2), build_procs (null = all cores), wandb {enabled, project, mode}`. W&B is optional and off by default; when enabled it syncs live (`mode: online`, the default; `offline` / `disabled` are also accepted).

## data.yaml
```yaml
sources:            # downloaded once into data/sources/ and reused by every experiment
  tranco: {url: ...}
  wordlists: {top_n: 60000, swahili_url: ...}     # english / german: wordfreq, swahili: LibreOffice Hunspell
aliases:            # reusable definitions; chunks refer to them by name (or define the thing inline)
  input: {name: {...}}  target: {name: {...}}  input_corruption: {name: [...]}  target_corruption: {name: [...]}
train: [chunk, ...]
eval:  [chunk, ...]
```
### Chunk
```yaml
- name: optional          # reported in the results (default chunk<i>)
  input: <alias | inline>
  target: <alias | inline>
  input_corruption: <alias | inline list>       # optional
  target_corruption: <alias | inline list>      # optional
  count: 1000
```
`for:` repeats a chunk: `for: {k: [0, 5, 10]}` or `for: {k: {range: [0, 20]}}` (inclusive, optional step as third value); `${k}` is substituted in every string
(`"${k}"` alone keeps its number type; quote it in yaml). Example: `{for: {k: {range: [0, 20]}}, name: "flip_${k}", input_corruption: [{type: flip, count: "${k}"}], ...}`.

Build order of one sample: **target** is sampled -> **target corruption** -> encoded into the QR code (the **input**) -> **input corruption**. The label is the
(corrupted) target text, or the mask for `classify_mask`; input corruption never changes the label.

### Input
`{mask: <value>}` with value: `0`..`7` | list (uniform among them) | `{mask: weight}` (weights need not sum to 1) | `uniform` (all 8) | `penalty` (the standard penalty rule, default).
Version and error correction are global.

### Target
A target is a list of **segments**, concatenated in order. A chunk's `target` is such a list (or the name of an alias holding one). A segment is a mapping with exactly one key:

```yaml
- sample: {source: tranco | english | german | swahili, group_id: 0, seed: 0, min_length: 0, max_length: <QR capacity>}   # source required, the rest optional
- fixed: ".com"                                                                  # a constant string
- repeat: {segments: [...], count_start: 3, count_end: 15, seed: 0}               # all required except seed; the count is uniform in [count_start, count_end]
- choice: {options: [...], weights: [3, 1], seed: 0}                              # options required; weights optional (need not sum to 1)
```
* **sample** draws one entry of the source (Tranco domains, or english / german / swahili words), restricted to lengths in `[min_length, max_length]`
  (`max_length` is at most the QR capacity). Entries with characters outside the charset are removed from the source before anything is drawn.
  **`group_id`** defines groups of sample segments across the whole dataset (train, eval and every test portion) that never share an entry: segments of the same source and
  the same group never get the same entry, so by default (group 0) no entry is ever reused. Segments in different groups are independent and may draw the same entries;
  with the same `seed` (and the same other settings) they draw the same values, which is how a target is repeated in several chunks.
  `seed` selects the pseudo-random stream; entries claimed by earlier portions persist (`data/<portion>/used.npz`), so rebuilding a test portion later still avoids them.
* **repeat** concatenates its `segments` a uniformly drawn number of times.
* **choice** picks one option (uniform, or by `weights`). An option is a segment or a list of segments (concatenated). A weighted choice between suffixes:
  `choice: {options: [{fixed: .com}, {fixed: .org}], weights: [3, 1]}`.
* `repeat` and `choice` nest freely. A random string is a `repeat` of a `choice` over one-character `fixed` options. Every `seed` defaults to 0: the draw is then a fixed function of the sample index.
* Only `fixed` strings are checked against the charset (a character outside it is a config error). A target longer than the QR capacity is re-generated up to `max_retries` times and then clipped (counted in the meta).
  When a source runs out of entries, the portion is short of samples; this is logged and stored in `meta.json`.

`english` = wordfreq filtered by the NLTK dictionary; german / swahili words that are also English are dropped.

### Corruption
`target_corruption` is a list of steps applied in order. Common keys: `protect` (characters never touched; they also separate *tokens*), `tokens` (indices of the
tokens to work on, default all). `per: string` treats the selected characters as one unit, `per: token` handles every token separately; `count` (int | `[lo, hi]` | `all`) is per unit.
* `{type: shuffle, count, per, tokens, protect}` - permute `count` characters among themselves
* `{type: change, count, per, tokens, protect, alphabet}` - replace `count` characters by a different one (alphabet default: charset minus protect)
* `{type: remap, map: {a: "4"}, prob: 0.5, min_one: true, tokens, protect}`

`input_corruption` is a list of steps applied to the code's modules (never to finder / timing / alignment patterns); per sample the count is drawn uniformly from its range:
* `{type: flip, count: 20 | [0, 20], region: encoding}`
* `{type: burst, count: 5, size: 3 | [h, w], mode: force1 | force0 | flip, region: encoding, overlap: false}`

`region`: `encoding` (all non-function modules), `dc` (data codewords), `ecc`, `codewords`, `format`, `remainder`, `version_info`.
Bursts that cannot be placed are skipped and counted in the meta.

## tests.yaml
```yaml
batch_size: 100
max_new_tokens: null        # null -> capacity + 2
portions:
  clean: [chunk, ...]       # portion name -> chunks
```
Result of every portion -> `results/<exp>/<portion>.json` (project root; `QR_RESULTS_DIR` relocates it): `success` (exact match for `decode`, accuracy for `classify_mask`), `n`, and the same for every chunk.

## Outputs, hashes, resuming
```
outputs/<exp>/  resolved.json  status.json  logs/run.log
                data/<portion>/ (inputs.npy, masks.npy, targets.npz, used.npz, meta.json)   tokenized/<portion>/   train/ (checkpoints, final/)
results/<exp>/<portion>.json
```
Three hashes of the *resolved* configuration decide what is reused: data (task, QR, charset, seeds, sources, train + eval chunks), training (data + model + training keys + reading order + grouping), and one per test portion.
Re-queuing an experiment continues what is unchanged (an interrupted training resumes from its last checkpoint) and restarts what changed: data change -> rebuild + retrain,
training change -> retrain on the same data, test portion change -> only that portion is rebuilt and re-run (re-submitting after a test change never retrains).
