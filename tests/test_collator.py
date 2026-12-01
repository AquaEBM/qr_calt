import sys, time
sys.path.insert(0, ".")
import numpy as np, segno
from qrcalt import layout as L
from qrcalt.tokens import QRCollator, build_tokenizer, detok

AUG = dict(max_flip=20, max_burst=10, burst_size=3, burst_mode="force1")
G = 4


def qr_bits(t, v=3):
    return "".join(map(str, np.array(segno.make(t, version=v, error="L", mask=0, mode="byte", micro=False, boost_error=False).matrix, dtype=np.uint8).ravel()))


def bits_from_ids(tok, ids, n=841):
    toks = tok.convert_ids_to_tokens(ids, skip_special_tokens=True)
    return np.array([int(c) for t in toks for c in format(int(t[1:]), f"0{G}b")][:n])


def test_clean_roundtrip():
    tok = build_tokenizer(G); col = QRCollator(tok, 3, 7, G)
    texts = ["dtv2009.gov", "mobile-arsenal.com.ua"]
    b = col([{"input": qr_bits(t), "target": t, "augment": False} for t in texts])
    for i, t in enumerate(texts):
        got = bits_from_ids(tok, b["input_ids"][i])
        want = L.change_order(np.frombuffer(qr_bits(t).encode(), dtype=np.uint8) - 48, 29, 7)
        assert (got == want).all() and len(tok.convert_ids_to_tokens(b["input_ids"][i], skip_special_tokens=True)) == 211
        lab = b["labels"][i]; lab = lab[lab >= 0]
        assert detok(tok.decode(lab, skip_special_tokens=True)) == t       # labels = target + </s>
        assert tok.convert_ids_to_tokens(b["decoder_input_ids"][i])[0] == "<s>"
    assert tok.convert_ids_to_tokens(b["input_ids"][0][:1]) == ["<s>"]


def test_damage_only_in_encoding_region():
    tok = build_tokenizer(G)
    s = qr_bits("example.com"); orig = np.frombuffer(s.encode(), dtype=np.uint8) - 48
    for kind in ("flip", "burst"):
        col = QRCollator(tok, 3, 0, G, damage=kind, augmentation=AUG, seed=1)    # order 0 -> row-major, easy to compare
        diffs = []
        for _ in range(30):
            b = col([{"input": s, "target": "example.com", "augment": True}])
            d = np.flatnonzero(bits_from_ids(tok, b["input_ids"][0]) != orig); diffs.append(len(d))
            assert not L.layout(3)["fn"].ravel()[d].any()
        assert 0 <= max(diffs) <= (20 if kind == "flip" else 90) and len(set(diffs)) > 3
    col = QRCollator(tok, 3, 0, G, damage="flip", augmentation=AUG)           # eval items are never corrupted
    b = col([{"input": s, "target": "x", "augment": False}])
    assert (bits_from_ids(tok, b["input_ids"][0]) == orig).all()


def test_speed():
    tok = build_tokenizer(G); col = QRCollator(tok, 3, 7, G, damage="flip", augmentation=AUG)
    items = [{"input": qr_bits(f"site{i}.com"), "target": f"site{i}.com", "augment": True} for i in range(16)]
    t = time.time()
    for _ in range(20): col(items)
    ms = (time.time() - t) / 20 * 1000
    print("collator ms/batch:", ms); assert ms < 100
