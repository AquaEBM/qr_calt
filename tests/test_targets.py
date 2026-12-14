import copy, random, sys
sys.path.insert(0, ".")
import numpy as np
from conftest import SMALL, write_exp
from qrcalt import config, targets
from qrcalt.sources import Pools


def setup(env, segments, **extra):
    spec = copy.deepcopy(SMALL); spec["data"]["aliases"]["target"]["t"] = segments
    spec["data"]["train"] = [{"input": "m0", "target": "t", "count": 10}]
    spec["experiment"].update(extra); write_exp(env, "x", **spec)
    cfg = config.load("x"); return cfg, Pools(cfg)


def ctx(cfg, pools, portion="train", banned=None): return targets.Ctx(cfg, pools, banned or {}, portion)
def gen(cfg, pools, n, c=None, ci=0): return targets.generate(cfg["portions"]["train"][0]["target"], n, c or ctx(cfg, pools), ci)
def sample(source="english", **kw): return {"sample": {"source": source, **kw}}
def fixed(s): return {"fixed": s}


def test_sample_claims_are_exclusive_across_portions_and_deterministic(env):
    cfg, pools = setup(env, [sample("tranco", max_length=14)])
    c1 = ctx(cfg, pools); a = gen(cfg, pools, 100, c1)
    assert len(set(a)) == 100 and all(len(x) <= 14 for x in a)
    b = gen(cfg, pools, 100, ctx(cfg, pools, "eval", {"tranco.0": c1.used("tranco.0").copy()}))
    assert not set(a) & set(b)
    assert gen(cfg, pools, 100) == a


def test_groups_and_seeds(env):
    for base in ([sample("tranco", max_length=14)], [sample(min_length=3, max_length=5), fixed(".com")]):      # one-step and per-sample paths
        cfg, pools = setup(env, base); c = ctx(cfg, pools)
        nt = lambda group, seed: config.norm_target([{"sample": {**base[0]["sample"], "group_id": group, "seed": seed}}, *base[1:]], "t", cfg["charset"], cfg["cap"])
        a = targets.generate(nt(1, 5), 40, c, 0)
        assert not set(a) & set(targets.generate(nt(1, 5), 40, c, 1))                  # same group: an entry is never drawn twice
        assert targets.generate(nt(2, 5), 40, c, 2) == a                               # another group, same seed: the same values
        assert targets.generate(nt(3, 6), 40, c, 3) != a                               # another seed: other values


def test_sources_running_out_are_logged(env):
    cfg, pools = setup(env, [sample("tranco", min_length=14, max_length=14)])
    a, b = pools.get("tranco").range(14, 14); c = ctx(cfg, pools)
    assert len(gen(cfg, pools, b - a + 50, c)) == b - a and c.stats["shortage"]["train/0"] == 50
    cfg, pools = setup(env, [sample(min_length=3, max_length=3), sample(min_length=3, max_length=3)])
    n3 = int((pools.get("english").lens == 3).sum()); c = ctx(cfg, pools)
    assert len(gen(cfg, pools, n3, c)) == n3 // 2 and c.stats["shortage"]["train/0"] == n3 - n3 // 2
    assert c.used("english.0").sum() == 2 * (n3 // 2)                                  # the failed attempts released their claims


def test_multi_segment_samples_claim_distinct_entries_and_respect_lengths(env):
    cfg, pools = setup(env, [sample(min_length=4, max_length=6), sample(min_length=4, max_length=6), fixed(".com")])
    c = ctx(cfg, pools); out = gen(cfg, pools, 100, c)
    assert len(out) == 100 and c.used("english.0").sum() == 200 and all(x.endswith(".com") and 9 <= len(x) <= 16 for x in out)


def test_too_long_targets_are_retried_then_clipped(env):
    cfg, pools = setup(env, [{"repeat": {"segments": [fixed("ab")], "count_start": 20, "count_end": 30}}], max_retries=3)
    c = ctx(cfg, pools); out = gen(cfg, pools, 50, c)
    assert all(len(x) == cfg["cap"] for x in out) and c.stats["clipped"] == 50 and c.stats["retries"] == 150


def test_repeat_and_choice(env):
    inner = {"repeat": {"segments": [fixed("a")], "count_start": 2, "count_end": 2}}
    cfg, pools = setup(env, [{"repeat": {"count_start": 2, "count_end": 3, "segments": [inner, {"choice": {"options": [fixed("-"), fixed("x")], "weights": [1, 0]}}]}}])
    assert set(gen(cfg, pools, 50)) == {"aa-aa-", "aa-aa-aa-"}
    cfg, pools = setup(env, [{"choice": {"options": [[fixed("a"), fixed("b")], fixed("c")], "weights": [3, 1]}}])
    out = gen(cfg, pools, 400); assert set(out) == {"ab", "c"} and out.count("ab") > 2 * out.count("c")
    letters = lambda seed: [{"repeat": {"count_start": 3, "count_end": 8, "seed": seed, "segments": [{"choice": {"seed": seed, "options": [fixed(c) for c in "abcdefgh"]}}]}}]
    cfg, pools = setup(env, letters(5)); a = gen(cfg, pools, 40)
    assert a == gen(cfg, pools, 40, ctx(cfg, pools, "other"), 3) and len(set(a)) > 20          # same seed -> same strings in any portion / chunk
    cfg, pools = setup(env, letters(6)); assert gen(cfg, pools, 40) != a


def test_target_corruption():
    r = random.Random(0)
    s = {"type": "shuffle", "count": "all", "per": "string", "tokens": [0], "protect": "."}
    out = targets.corrupt_text("abcdefgh.com", [s], r)
    assert out.endswith(".com") and sorted(out[:8]) == sorted("abcdefgh")
    ch = {"type": "change", "count": [2, 2], "per": "string", "tokens": None, "protect": ".", "alphabet": "xyz"}
    out = targets.corrupt_text("abcdef.com", [ch], r); assert sum(a != b for a, b in zip(out, "abcdef.com")) == 2 and out[6] == "."
    lt = {"type": "remap", "map": {"o": "0"}, "prob": 0.0, "tokens": [0], "protect": ".", "min_one": True}
    assert targets.corrupt_text("foo.com", [lt], r).count("0") == 1 and targets.corrupt_text("foo.com", [lt], r).endswith(".com")
    out = targets.corrupt_text("abc.def", [{**ch, "count": [1, 1], "per": "token", "tokens": None}], r)
    assert out[3] == "." and out[:3] != "abc" and out[4:] != "def"
