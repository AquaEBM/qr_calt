import copy, sys
sys.path.insert(0, ".")
import pytest
from conftest import SMALL, write_exp
from qrcalt import config


def small(env, name="base", target=None, **over):
    spec = copy.deepcopy(SMALL)
    for k, v in over.items(): spec[k] = config.deep_merge(spec[k], v) if isinstance(v, dict) else v
    if target is not None: spec["data"]["aliases"]["target"]["tr"] = target       # replace, not merge
    return write_exp(env, name, **spec)


def test_default_experiment_and_folders():
    c = config.load("default")
    assert c["cap"] == 53 and c["max_sequence_length"] == 213 and len(c["portions"]["test"]["flip"]) == 21
    assert c["train"]["batch_size"] == 32 and c["train"]["warmup_ratio"] == 0.05 and c["train"]["wandb"]["mode"] == "online"
    assert c["portions"]["test"]["flip"][3]["input_corruption"][0]["count"] == [3, 3]
    assert config.experiments_dir() == config.ROOT / "config" / "experiments" and config.load_scheduler()["gpus"]


def test_sequence_length_follows_version():
    for v in (1, 7, 40):
        n = 17 + 4 * v
        assert config.max_sequence_length(v, 4, 10) == max(-(-n * n // 4) + 2, 12)


def test_inheritance_and_alias(env):
    small(env, "base")
    write_exp(env, "child", experiment="extends: base\ndata_seed: 5\n", model={"d_model": 64},
              tests={"portions": {"clean": None, "mine": [{"input": "m0", "target": "tr", "count": 5}]}})
    c = config.load("child")
    assert c["data_seed"] == 5 and c["model"]["d_model"] == 64 and c["qr"] == {"version": 2, "ec": "L"}
    assert list(c["portions"]["test"]) == ["mine"] and c["portions"]["train"][0]["count"] == 200


def test_hashes_react_only_to_what_matters(env):
    write_exp(env, "base", **copy.deepcopy(SMALL)); raw = config.load_raw("base"); base = config.load("base")["hashes"]
    variant = lambda name, **files: (write_exp(env, name, experiment="extends: base\n", **files), config.load(name)["hashes"])[1]
    assert variant("rt", train={"eval_steps": 7, "save_steps": 7, "logging_steps": 7, "build_procs": 3, "wandb": {"enabled": True}}) == base
    for name, files in (("lr", {"train": {"learning_rate": 0.1}}), ("model", {"model": {"d_model": 64}}), ("bs", {"train": {"batch_size": 8}})):
        h = variant(name, **files)
        assert h["data"] == base["data"] and h["train"] != base["train"] and h["test"] == base["test"], name
    h = variant("tc", data={"train": [{**raw["data"]["train"][0], "count": 201}]})
    assert h["data"] != base["data"] and h["train"] != base["train"] and h["test"]["clean"] != base["test"]["clean"]
    edited = [{**raw["tests"]["portions"]["clean"][0], "count": 31}]
    h = variant("ep", tests={"portions": {"clean": edited, "other": edited}})
    assert h["data"] == base["data"] and h["train"] == base["train"] and h["test"]["clean"] != base["test"]["clean"] and "other" in h["test"]


def test_for_loop_and_substitution(env):
    small(env, "f", tests={"portions": {"sweep": [{"for": {"k": {"range": [0, 4, 2]}}, "name": "k_${k}", "input": "m0", "target": "tr", "count": 5,
                                                   "input_corruption": [{"type": "flip", "count": "${k}"}]}]}})
    ch = config.load("f")["portions"]["test"]["sweep"]
    assert [c["name"] for c in ch] == ["k_0", "k_2", "k_4"] and ch[2]["input_corruption"][0]["count"] == [4, 4]


def test_segment_defaults_and_nesting(env):
    pair = [{"fixed": "b"}, {"sample": {"source": "tranco", "max_length": 999, "group_id": 3, "seed": 9}}]
    small(env, "n", target=[{"sample": {"source": "english"}},
                            {"repeat": {"count_start": 1, "count_end": 2, "segments": [{"choice": {"options": [{"fixed": "a"}, pair], "weights": [1, 2]}}]}}])
    t = config.load("n")["portions"]["train"][0]["target"]; cap = config.load("n")["cap"]
    assert t[0] == {"type": "sample", "id": 0, "source": "english", "group_id": 0, "seed": 0, "min_length": 0, "max_length": cap}
    rep = t[1]; ch = rep["segments"][0]
    assert rep["seed"] == 0 and (rep["count_start"], rep["count_end"]) == (1, 2) and ch["weights"] == [1.0, 2.0]
    assert [len(o) for o in ch["options"]] == [1, 2] and ch["options"][1][1]["max_length"] == cap and ch["options"][1][1]["group_id"] == 3
    ids = [rep["id"], ch["id"], ch["options"][0][0]["id"], *(x["id"] for x in ch["options"][1])]
    assert len(set(ids)) == len(ids)


S = lambda **kw: {"source": "english", **kw}
@pytest.mark.parametrize("patch,msg", [
    (dict(target=[{"sample": {"group_id": 1}}]), "missing required key 'source'"),
    (dict(target=[{"sample": S(source="latin")}]), "source"),
    (dict(target=[{"sample": S(min_length=9, max_length=3)}]), "min_length"),
    (dict(target=[{"sample": S(bogus=1)}]), "bogus"),
    (dict(target=[{"fixed": "A"}]), "charset"),
    (dict(target=[{"phrase": {}}]), "unknown segment type"),
    (dict(target=[{"fixed": "a", "sample": S()}]), "exactly one key"),
    (dict(target=[{"repeat": {"segments": [{"fixed": "a"}], "count_start": 3, "count_end": 1}}]), "count_start"),
    (dict(target=[{"repeat": {"segments": [{"fixed": "a"}], "count_start": 1}}]), "count_end"),
    (dict(target=[{"choice": {"options": [{"fixed": "a"}, {"fixed": "b"}], "weights": [1]}}]), "weights"),
    (dict(data={"train": [{"input": "nope", "target": "tr", "count": 1}]}), "unknown alias"),
    (dict(data={"aliases": {"input": {"m0": {"mask": 9}}}}), "0-7"),
    (dict(experiment={"qr": {"version": 41}}), "1-40"),
    (dict(experiment={"charset": "ab c"}), "charset"),
    (dict(train={"warmup_ratio": 1.5}), "between 0 and 1"),
])
def test_validation_errors(env, patch, msg):
    small(env, "bad", **patch)
    with pytest.raises(config.ConfigError, match=msg): config.load("bad")
