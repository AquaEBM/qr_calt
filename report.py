"""Reports from completed runs.  Everything is read from results/<exp>/<ts>/ ; nothing is recomputed.

  python report.py list [EXP]                         runs and their status
  python report.py run EXP [--ts TS]                  report for ONE run  -> reports/EXP/TS/report.md (+ png)
  python report.py paper [--pin EXP=TS ...]           paper-style Tables 1-5 / Figs 6-8 -> reports/paper/<now>/

`run` uses the latest completed run of EXP unless --ts is given. Curves are overlaid with the pyzbar baseline and the
Theorem 4.1 theory curve of the matching baseline experiment (baseline_<dataset>), when it has been run.
`paper` takes, for every experiment, its latest completed run (override with --pin base_v3_m0=2026-11-28_09-15)
and records the exact runs used in sources.json, so a paper report is reproducible.
"""
import argparse, datetime as dt, json, math, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qrcalt import config, runs

pct = lambda x: "--" if x is None else f"{100 * x:.1f}"
def md(rows, head): return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"
def jload(p): return json.load(open(p)) if Path(p).exists() else None
def eval_of(exp, ts): return jload(runs.run_dir("results", exp, ts) / "eval.json")
def curve(d): ks = sorted(map(int, d)); return ks, [d[str(k)]["success"] if isinstance(d[str(k)], dict) else d[str(k)] for k in ks]


def baseline_for(dataset):
    exp = f"baseline_{dataset}"
    ts = runs.latest_complete(exp) if exp in config.experiments() else None
    return (jload(runs.run_dir("results", exp, ts) / "baseline.json"), f"{exp}/{ts}") if ts else (None, None)


def plot_curves(path, series, xlabel, title=None):
    plt.figure(figsize=(6, 4))
    for label, (ks, ys), style in series:
        plt.plot(ks, ys, style, label=label, **({"lw": 4, "alpha": .5} if label == "Theoretical" else {}))
    plt.xlabel(xlabel); plt.ylabel("success rate"); plt.ylim(0, 1.02); plt.grid(alpha=.3); plt.legend(fontsize=8)
    if title: plt.title(title, fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ------------------------------------------------------------------ one run
def report_run(exp, ts=None):
    ts = runs.latest_complete(exp, ts)
    if ts is None: raise SystemExit(f"no completed run found for {exp}" + (f"/{ts}" if ts else ""))
    out = runs.run_dir("reports", exp, ts); out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"): old.unlink()          # regenerate cleanly
    cfg = jload(runs.run_dir("results", exp, ts) / "config.json"); st = runs.read_status(exp, ts)
    ex = cfg["experiment"]
    L = [f"# {exp}  ({ts})\n", f"- config hash: `{st.get('config_hash')}`  |  started {st.get('started')}  |  finished {st.get('finished')}",
         f"- dataset `{ex['dataset']}` (v{ex['version']}-{ex['ec']}), order {ex['order']}, damage {ex['damage']}, task {ex['task']}, paper: {ex.get('paper')}"]
    if cfg["kind"] == "model":
        t = cfg["train"]
        L.append(f"- lr {t['learning_rate']} ({t['lr_scheduler_type']}, warmup {t['warmup_steps']} steps), batch {t['batch_size']}, epochs {t['num_train_epochs']}, "
                 f"input group {cfg['corruption']['input_group_bits']} bits, seed {t['seed']}")
    fin = jload(runs.run_dir("runs", exp, ts) / "final.json")
    if fin: L.append(f"- evaluated model: {fin['source']} validation checkpoint" + (f" (step {fin['step']}, validation success {pct(fin['val_success'])}%)" if fin["source"] == "best" else ""))
    L.append(f"- run dir: `{runs.run_dir('runs', exp, ts)}`  results: `{runs.run_dir('results', exp, ts)}`\n")
    base, bsrc = baseline_for(ex["dataset"])
    if cfg["kind"] == "baseline":
        r = jload(runs.run_dir("results", exp, ts) / "baseline.json"); base, bsrc = r, f"{exp}/{ts}"
        res = {}
    else:
        res = eval_of(exp, ts) or {}
    if base: L.append(f"Baseline overlay from `{bsrc}`.\n")

    if "clean" in res: L.append(f"## Clean test set\n\nsuccess **{pct(res['clean']['success'])}%**, mean similarity {res['clean']['similarity']:.3f} (n={res['clean']['n']})\n")
    if "maskcls" in res: L.append(f"## Mask classification\n\naccuracy **{pct(res['maskcls']['accuracy'])}%**\n")
    for key, label, xl in (("flip", "random bit flips", "number of flips"), ("burst", "3x3 bursts", "number of bursts")):
        series = []
        if key in res: series.append(("Transformer", curve(res[key]), "o-"))
        if (key in res or cfg["kind"] == "baseline") and base and key in base: series.append(("pyzbar", curve(base[key]), "x--"))
        if key == "flip" and (key in res or cfg["kind"] == "baseline") and base and "theory" in base: series.append(("Theoretical", curve(base["theory"]), "-"))
        if series:
            plot_curves(out / f"{key}.png", series, xl)
            ks, ys = series[0][1]
            L.append(f"## Success under {label}\n\n![{key}]({key}.png)\n\n" + md([[k, *[pct(s[1][1][i]) for s in series]] for i, k in enumerate(ks)], [xl, *[s[0] for s in series]]))
    if "dcecc" in res:
        plot_curves(out / "dcecc.png", [(p.upper(), curve(res["dcecc"][p]), "o-") for p in ("dc", "ecc")], "number of flips")
        L.append("## Flips only in data codewords (DC) vs error-correction codewords (ECC)\n\n![dcecc](dcecc.png)\n")
    if "gen" in res:
        names = list(res["gen"]); L.append("## Generalization (success %)\n\n" + md([[pct(res["gen"][n]["success"]) for n in names]], names))
        if res.get("gen_flip"):
            plot_curves(out / "gen_flip.png", [(n, curve(d), "o-") for n, d in res["gen_flip"].items()], "number of flips"); L.append("![gen_flip](gen_flip.png)\n")
    if "permask" in res:
        meta = jload(Path(config.data_root()) / ex["dataset"] / "meta.json") or {}
        rows = [["success %"] + [pct(res["permask"][str(m)]["success"]) if res["permask"].get(str(m)) else "--" for m in range(8)]]
        if "train_mask_pct" in meta: rows.append(["train share %"] + meta["train_mask_pct"])
        L.append("## Per-mask success\n\n" + md(rows, ["", *map(str, range(8))]))
    smp = jload(runs.run_dir("results", exp, ts) / "samples.json") or {}
    for key, ttl in (("clean", "clean"), ("flip_max", "maximum flips")):
        if key in smp:
            L.append(f"## Examples ({ttl}, first 10)\n\n" + md([["ok" if t == p else "x", t, p] for t, p in smp[key][:10]], ["", "ground truth", "prediction"]))
    (out / "report.md").write_text("\n".join(L)); print("wrote", out / "report.md")


# -------------------------------------------------------------- paper report
def report_paper(pins):
    ex = config.experiments(); used = {}
    def R(name):
        ts = runs.latest_complete(name, pins.get(name))
        if ts: used[name] = ts
        return (eval_of(name, ts) or {}) if ts else None
    out = runs.tree("reports") / "paper" / dt.datetime.now().strftime("%Y-%m-%d_%H-%M"); out.mkdir(parents=True, exist_ok=True)
    T = []
    rows = []
    for v in (1, 2, 3):
        vals = [((R("base_v3_m0" if (v, m) == (3, 0) else f"main_v{v}_m{m}") or {}).get("clean") or {}).get("success") for m in range(8)]
        ok = [x for x in vals if x is not None]; rows.append([f"Version {v}", *map(pct, vals), pct(np.mean(ok)) if ok else "--"])
    T.append(("Table 3 - success rate (%) per version/mask (L)", md(rows, ["", *map(str, range(8)), "Avg"])))
    T.append(("Table 2 - linearization order (v3, L)", md([[t, pct(((R(n) or {}).get("clean") or {}).get("success"))] for t, n in
        (("(a) order 0", "order0_v3_m0"), ("(b) order 2", "order2_v3_m0"), ("(c) order 5", "order5_v3_m0"), ("(d) order 7", "base_v3_m0"))], ["order", "success %"])))
    a = R("auto_v3")
    if a and "permask" in a:
        meta = jload(Path(config.data_root()) / "v3_L_auto" / "meta.json") or {}
        sr = [a["permask"].get(str(m)) for m in range(8)]; avg = np.mean([s["success"] for s in sr if s])
        T.append(("Table 1 - automatically selected mask", md([["Success %", *[pct(s["success"]) if s else "--" for s in sr], pct(avg)],
                 ["Proportion %", *meta.get("train_mask_pct", [None] * 8), "-"]], ["", *map(str, range(8)), "Avg"])))
    b = R("base_v3_m0") or {}
    if "gen" in b:
        names = list(b["gen"]); T.append(("Table 5 - generalization (v3, L, mask 0)", md([[pct(b["gen"][n]["success"]) for n in names]], names)))
    m = R("maskcls_v3")
    if m and "maskcls" in m: T.append(("App C - mask classification", f"accuracy: {pct(m['maskcls']['accuracy'])}%\n"))
    smp = jload(runs.run_dir("results", "base_v3_m0", used["base_v3_m0"]) / "samples.json") if "base_v3_m0" in used else None
    if smp:
        T.append(("Table 4 - examples (first 8)", md([[k, "ok" if t == p else "x", t, p] for k in ("clean", "flip_max") for t, p in smp.get(k, [])[:8]], ["set", "", "ground truth", "prediction"])))

    def fig(name, kind, da_exp, bdata="v3_L_m0"):
        base, _ = baseline_for(bdata); series = []
        for lab, e, st in (("Transformer", "base_v3_m0", "o-"), ("Transformer (DA)", da_exp, "s-")):
            r = R(e)
            if r and kind in r: series.append((lab, curve(r[kind]), st))
        if base and kind in base: series.append(("pyzbar", curve(base[kind]), "x--"))
        if kind == "flip" and base and "theory" in base: series.append(("Theoretical", curve(base["theory"]), "-"))
        if series: plot_curves(out / name, series, "number of flips" if kind == "flip" else "number of 3x3 bursts")
    fig("fig6a_flip.png", "flip", "da_flip_v3_m0"); fig("fig6b_burst.png", "burst", "da_burst_v3_m0")
    for kind, suf in (("flip", "daflip"), ("burst", "daburst")):          # Fig 7
        series = []
        for i, ec in enumerate("LMQH"):
            for nm, st, lab in ((f"sens_{ec}", "-", ec), (f"sens_{ec}_{suf}", "--", f"{ec} (DA)")):
                r = R(nm)
                if r and kind in r: series.append((lab, curve(r[kind]), st))
        if series: plot_curves(out / f"fig7_{kind}.png", series, "number of flips" if kind == "flip" else "number of 3x3 bursts")
    series = []                                                              # Fig 8
    for nm, suf in (("sens_L", ""), ("sens_L_daflip", " (DA)")):
        r = R(nm)
        if r and "dcecc" in r: series += [(p.upper() + suf, curve(r["dcecc"][p]), "o-" if not suf else "s--") for p in ("dc", "ecc")]
    if series: plot_curves(out / "fig8_dc_ecc.png", series, "number of flips")
    if b.get("gen_flip"):                                                    # generalization curves (+ hypergeometric P(X<=r))
        series = [(n, curve(d), "o-") for n, d in b["gen_flip"].items()]
        gp = Path(config.data_root()) / "generalization" / "english" / "test_raw.txt"
        if gp.exists():
            tg = [l.split("#", 1)[1].strip() for l in open(gp)]; ns = np.minimum(8 * np.array([len(t) for t in tg]), 598)
            def hyp(n, k, r, N=598):
                c = lambda x, y: math.comb(x, y) if 0 <= y <= x else 0
                return sum(c(n, j) * c(N - n, k - j) / c(N, k) for j in range(min(r, k, n) + 1))
            for r in (0, 1, 2): series.append((f"P(X<={r})", (list(range(21)), [float(np.mean([hyp(int(n), k, r) for n in ns[:300]])) for k in range(21)]), "--"))
        plot_curves(out / "generalization_flip.png", series, "number of flips")
    (out / "tables.md").write_text("\n".join(f"## {t}\n\n{x}" for t, x in T))
    json.dump(used, open(out / "sources.json", "w"), indent=1)
    print((out / "tables.md").read_text()); print("report dir:", out, "| figures:", sorted(f.name for f in out.glob("*.png")))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    l = sp.add_parser("list"); l.add_argument("exp", nargs="?")
    r = sp.add_parser("run"); r.add_argument("exp"); r.add_argument("--ts")
    p = sp.add_parser("paper"); p.add_argument("--pin", nargs="*", default=[], metavar="EXP=TS")
    a = ap.parse_args()
    if a.cmd == "list":
        for e in ([a.exp] if a.exp else list(config.experiments())):
            for x in runs.list_runs(e): print(f"{e:<24} {x['timestamp']:<18} complete={x['complete']} hash={x['config_hash']}")
    elif a.cmd == "run": report_run(a.exp, a.ts)
    else: report_paper(dict(x.split("=", 1) for x in a.pin))


if __name__ == "__main__":
    main()
