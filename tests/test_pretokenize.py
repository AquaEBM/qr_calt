import sys
sys.path.insert(0, ".")
import numpy as np, pytest, segno, torch
from qrcalt import pretokenize as P
from qrcalt.tokens import QRCollator, QRDataset, build_tokenizer

AUG = dict(max_flip=20, max_burst=10, burst_size=3, burst_mode="force1")
G, DOMAINS = 4, [f"site{i}-test.com" for i in range(30)] + ["a.io", "mobile-arsenal.com.ua", "x9.de"]


def bits(t): return "".join(map(str, np.array(segno.make(t, version=3, error="L", mask=0, mode="byte", micro=False, boost_error=False).matrix, dtype=np.uint8).ravel()))


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("QR_DATA", str(tmp_path))
    for split, doms in (("train", DOMAINS[:25]), ("test", DOMAINS[25:])):
        (tmp_path / "t").mkdir(exist_ok=True)
        (tmp_path / "t" / f"{split}_raw.txt").write_text("".join(f"{bits(d)} # {d}\n" for d in DOMAINS if d in doms))
    return tmp_path


def same(a, b):
    assert a.keys() == b.keys()
    for k in a: assert torch.equal(a[k], b[k]), k


@pytest.mark.parametrize("order", [7, 0])
def test_pretokenized_batches_equal_on_the_fly_batches(data, order):
    tok = build_tokenizer(G)
    d = P.ensure_tokenized("t", "train", 3, order, G)
    ds, raw = P.PretokDataset(d), QRDataset.from_file(str(data / "t" / "train_raw.txt"))
    pc, sc = P.PretokCollator(tok, 3, order, G), QRCollator(tok, 3, order, G)
    for idx in ([0, 1, 2, 3], [24, 5, 17], list(range(25))):
        same(pc([ds[i] for i in idx]), sc([raw[i] for i in idx]))


@pytest.mark.parametrize("damage", ["flip", "burst"])
def test_augmentation_path_equals_string_path(data, damage):
    tok = build_tokenizer(G)
    d = P.ensure_tokenized("t", "train", 3, 7, G)
    ds, raw = P.PretokDataset(d, use_bits=True, augment=True), QRDataset.from_file(str(data / "t" / "train_raw.txt"), augment=True)
    pc = P.PretokCollator(tok, 3, 7, G, damage=damage, augmentation=AUG, seed=3)     # same seed -> same corruption draws
    sc = QRCollator(tok, 3, 7, G, damage=damage, augmentation=AUG, seed=3)
    for _ in range(5):
        same(pc([ds[i] for i in range(8)]), sc([raw[i] for i in range(8)]))


def test_cache_is_reused_and_rebuilt_when_raw_changes(data):
    d = P.ensure_tokenized("t", "test", 3, 7, G); stamp = (d / "inputs.npy").stat().st_mtime_ns
    assert P.ensure_tokenized("t", "test", 3, 7, G) == d and (d / "inputs.npy").stat().st_mtime_ns == stamp   # reused
    f = data / "t" / "test_raw.txt"; f.write_text(f.read_text() + f"{bits('new.com')} # new.com\n")
    d2 = P.ensure_tokenized("t", "test", 3, 7, G)
    assert len(P.PretokDataset(d2)) == len(DOMAINS[25:]) + 1                                              # rebuilt
    sub = P.PretokDataset(d2).subset([0, 2])
    assert len(sub) == 2 and sub[1]["target"] == P.PretokDataset(d2)[2]["target"]
