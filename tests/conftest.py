import random, sys
sys.path.insert(0, ".")
import pytest, yaml

from qrcalt import sources


def fake_domains(n=3000):
    rng = random.Random(0); out = []
    for i in range(n):
        out.append("".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789-", k=rng.randint(2, 14))) + rng.choice([".com", ".org", ".co.uk", ".io"]))
    return list(dict.fromkeys(out))


def fake_words(lang, n=1500):
    rng = random.Random({"english": 1, "german": 2, "swahili": 3}[lang])
    return list(dict.fromkeys("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(2, 10))) for _ in range(n)))


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolated experiments / outputs / data / queue dirs and offline fake sources."""
    for k, d in (("QR_EXPERIMENTS_DIR", "experiments"), ("QR_OUTPUTS_DIR", "outputs"), ("QR_DATA", "data"), ("QR_QUEUE_DIR", "queue")):
        monkeypatch.setenv(k, str(tmp_path / d))
    (tmp_path / "experiments").mkdir()
    monkeypatch.setattr(sources, "tranco_domains", lambda src: fake_domains())
    monkeypatch.setattr(sources, "_cached_words", lambda lang, src: fake_words(lang))
    return tmp_path


def write_exp(root, name, **files):
    d = root / "experiments" / name; d.mkdir(parents=True, exist_ok=True)
    for f, content in files.items():
        (d / f"{f}.yaml").write_text(yaml.safe_dump(content, sort_keys=False) if not isinstance(content, str) else content)
    return d


SMALL = {
    "experiment": {"task": "decode", "qr": {"version": 2, "ec": "L"}, "max_retries": 5},
    "model": {"d_model": 32},
    "train": {"learning_rate": 1e-4, "batch_size": 4, "num_train_epochs": 1, "build_procs": 1},
    "data": {"aliases": {"input": {"m0": {"mask": 0}}, "target": {"tr": [{"sample": {"source": "tranco", "max_length": 14}}]}},
             "train": [{"input": "m0", "target": "tr", "count": 200}], "eval": [{"input": "m0", "target": "tr", "count": 20}]},
    "tests": {"portions": {"clean": [{"name": "clean", "input": "m0", "target": "tr", "count": 30}]}},
}


import copy

import numpy as np
import segno


def qr_bits(text, version=2, ec="L", mask=0):
    return np.array(segno.make(text, version=version, error=ec, mask=int(mask), mode="byte", micro=False, boost_error=False).matrix, np.uint8).ravel()


def spec(mut=None):
    s = copy.deepcopy(SMALL)
    if mut: mut(s)
    return s


def make_cfg(env, name="x", mut=None):
    from qrcalt import config
    write_exp(env, name, **spec(mut)); return config.load(name)


@pytest.fixture
def streams():
    """experiment.run() redirects stdout / stderr to its log: put them back afterwards."""
    out, err = sys.stdout, sys.stderr
    yield
    sys.stdout, sys.stderr = out, err
