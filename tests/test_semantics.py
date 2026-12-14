"""Properties of built portions: claims, corruption regions and counts, repeated targets."""
import sys
sys.path.insert(0, ".")
import numpy as np, pytest
from conftest import make_cfg, qr_bits
from qrcalt import builder, experiment, layout as L, storage

WORD = lambda: {"sample": {"source": "english", "min_length": 3, "max_length": 6}}
PAIR = [WORD(), WORD(), {"choice": {"options": [{"fixed": ".com"}, {"fixed": ".org"}]}}]
same = lambda g: [{"sample": {"source": "tranco", "max_length": 14, "group_id": g, "seed": 2}}]   # one group per chunk: a repeated target
FLIP = lambda k, region="encoding": [{"type": "flip", "count": k, "region": region}]
BURST = lambda k: [{"type": "burst", "count": k, "size": 3, "mode": "force1"}]


def mut(s):
    al = s["data"]["aliases"]
    al["target"]["pair"] = PAIR
    al["target_corruption"] = {"shuf": [{"type": "shuffle", "count": "all", "per": "string", "tokens": [0], "protect": "."}],
                               "remap": [{"type": "remap", "map": {"a": "4", "e": "3"}, "prob": 0.5, "tokens": [0], "protect": "."}]}
    s["data"]["train"][0]["count"] = 400
    sweep = lambda name, g0, ks, step: [{"name": f"{name}_{k}", "input": "m0", "target": same(g0 + i), "count": 25, "input_corruption": step(k)} for i, k in enumerate(ks)]
    s["tests"]["portions"] = {
        "clean": [{"name": "clean", "input": "m0", "target": "tr", "count": 30}],
        "flip": sweep("flip", 1, [0, 7, 20], FLIP), "burst": sweep("burst", 11, [0, 3, 6], BURST),
        "dc": sweep("dc", 21, [5], lambda k: FLIP(k, "dc")), "ecc": sweep("ecc", 22, [5], lambda k: FLIP(k, "ecc")),
        "range": [{"name": "range", "input": "m0", "target": same(23), "count": 25, "input_corruption": [{"type": "flip", "count": [2, 6]}]}],
        "tc": [{"name": "plain", "input": "m0", "target": same(31), "count": 25},
               {"name": "shuffled", "input": "m0", "target": same(32), "target_corruption": "shuf", "count": 25},
               {"name": "remapped", "input": "m0", "target": same(33), "target_corruption": "remap", "count": 25}],
        "gen": [{"name": "english", "input": "m0", "target": "pair", "count": 25}, {"name": "again", "input": "m0", "target": "pair", "count": 25}]}


@pytest.fixture
def built(env):
    cfg = make_cfg(env, mut=mut); experiment.build_train_eval(cfg)
    for n, ch in cfg["portions"]["test"].items(): experiment.ensure_portion(cfg, f"test_{n}", ch, cfg["hashes"]["test"][n])
    return cfg, {d.name: storage.Portion(d) for d in sorted(builder.portion_dir("x", "train").parent.iterdir())}


def test_a_group_never_shares_an_entry_across_portions(built):
    cfg, P = built
    base = set(P["train"].texts()) | set(P["eval"].texts())
    for k, p in P.items():
        assert not p.meta["shortage"] and not p.meta["clipped"] and not p.meta["unplaced_bursts"], k
    for k in ("test_clean", "test_gen"): assert not set(P[k].texts()) & base                       # group 0 is shared with train / eval
    gen = P["test_gen"].texts(); assert len(set(gen)) == 50                                         # two chunks of one definition: distinct
    keys = {key for p in P.values() for key in p.used()}
    for key in keys:
        sets = [set(p.used()[key].tolist()) for p in P.values() if key in p.used()]
        assert sum(map(len, sets)) == len(set().union(*sets)), key                                  # no entry claimed by two portions
    assert P["test_gen"].used()["english.0"].size == 2 * 50                                         # two words per sample


def test_corruption_stays_in_its_region_with_the_configured_count(built):
    cfg, P = built
    v, ec, n = 2, "L", 25; fn = L.layout(v)["fn"].ravel()
    for name, chunks in cfg["portions"]["test"].items():
        p = P[f"test_{name}"]; tx = p.texts()
        for c, mc in zip(chunks, p.meta["chunks"]):
            diffs = [np.flatnonzero(np.unpackbits(p.inputs[i])[:n * n] != qr_bits(tx[i], v, ec, p.masks[i])) for i in range(mc["start"], mc["start"] + mc["n"])]
            counts, steps = np.array([len(d) for d in diffs]), c["input_corruption"]
            if not steps:
                assert counts.max() == 0, (name, c["name"])                    # the code encodes exactly the label text
                continue
            allowed = set(np.concatenate([L.region_indices(v, ec, s["region"]) for s in steps]).tolist())
            assert all(set(d.tolist()) <= allowed and not fn[d].any() for d in diffs), (name, c["name"])
            if steps[0]["type"] == "flip":
                lo, hi = steps[0]["count"]
                assert lo <= counts.min() and counts.max() <= hi and (lo != hi or (counts == lo).all()), (c["name"], counts)
            elif steps[0]["count"][0] == 0:
                assert counts.max() == 0


def test_repeated_targets_vary_only_the_input(built):
    cfg, P = built
    for name in ("flip", "burst"):
        p = P[f"test_{name}"]; tx = p.texts(); ch = p.meta["chunks"]
        first = tx[ch[0]["start"]:ch[0]["start"] + ch[0]["n"]]
        assert all(tx[c["start"]:c["start"] + c["n"]] == first for c in ch)
        assert not (np.asarray(p.inputs[ch[0]["start"]]) == np.asarray(p.inputs[ch[-1]["start"]])).all()


def test_target_corruption_is_applied_to_the_label(built):
    cfg, P = built
    p = P["test_tc"]; tx = p.texts(); c = p.meta["chunks"]
    plain, shuf, remap = (tx[x["start"]:x["start"] + x["n"]] for x in c)
    split = lambda t: t.split(".", 1) if "." in t else (t, "")
    assert any(a != b for a, b in zip(plain, shuf)) and any(a != b for a, b in zip(plain, remap))
    for a, b in zip(plain, shuf):
        assert sorted(split(a)[0]) == sorted(split(b)[0]) and a[len(split(a)[0]):] == b[len(split(b)[0]):]     # permutation of the first token only
    for a, b in zip(plain, remap):
        assert len(a) == len(b) and all(x == y or (x, y) in (("a", "4"), ("e", "3")) for x, y in zip(a, b))
