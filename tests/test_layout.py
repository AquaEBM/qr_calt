import numpy as np, segno, sys
sys.path.insert(0, ".")
from qrcalt import layout as L

def matrix(text, v, ec="L", mask=0):
    q = segno.make(text, version=v, error=ec, mask=mask, mode="byte", micro=False, boost_error=False)
    return np.array(q.matrix, dtype=np.uint8), q

def test_counts():
    assert L.size_of(3) == 29
    assert len(L.split_regions(3, "L")["region"]) == 598
    assert len(L.split_regions(2, "L")["region"]) == 390
    assert len(L.split_regions(2, "M")["ecc"]) == 16 * 8
    assert len(L.split_regions(3, "L")["format"]) == 30

def test_function_patterns_vs_segno():
    # finder/timing/alignment modules must be identical for different texts / masks
    for v in (1, 2, 3):
        ms = [matrix(t, v, "L", mk)[0] for t, mk in (("a.com", 0), ("zzzzzz.org", 3), ("q-9.net", 5))]
        fn = L.layout(v)["fn"]
        for m in ms[1:]:
            assert (m[fn] == ms[0][fn]).all()

def test_zigzag_header():
    # unmask mask-0, read codewords in zigzag order: byte mode 0100 + 8-bit count + chars
    for v in (1, 2, 3):
        txt = "hello-1.com"
        m, _ = matrix(txt, v, "L", 0)
        n = m.shape[0]
        bits = []
        for r, c in L.zigzag(v):
            b = int(m[r, c]) ^ int((r + c) % 2 == 0)
            bits.append(b)
        s = "".join(map(str, bits))
        assert s[:4] == "0100", s[:12]
        assert int(s[4:12], 2) == len(txt)
        assert s[12:12 + 8] == format(ord("h"), "08b")

def test_orders_match_old_loop():
    n = 5
    a = np.arange(n * n)
    sq = a.reshape(n, n)
    old7 = [sq[r][c] for c in range(n - 1, -1, -1) for r in range(n - 1, -1, -1)]
    assert list(L.change_order(a, n, 7)) == old7
    old5 = [sq[r][c] for c in range(n) for r in range(n - 1, -1, -1)]
    assert list(L.change_order(a, n, 5)) == old5
    old3 = [sq[r][c] for c in range(n - 1, -1, -1) for r in range(n)]
    assert list(L.change_order(a, n, 3)) == old3

def test_corruption():
    rng = np.random.default_rng(0)
    m, _ = matrix("example.com", 3)
    b = m.ravel()
    out, idx = L.flip_random(b, 3, 20, rng)
    assert (out != b).sum() == 20 and L.layout(3)["fn"].ravel()[idx].sum() == 0
    out, _ = L.burst_boxes(b, 3, 10, rng, "force1")
    assert (out[L.layout(3)["fn"].ravel()] == b[L.layout(3)["fn"].ravel()]).all()

def test_theory_matches_paper_notebook():
    # values hard-coded in the old generalization_graph/graph.py ("theory")
    ref = {8: 0.5907021237667102, 9: 0.24383951677777685, 10: 0.07930297183391956, 20: 5.10108920259689e-09}
    for k in range(8):
        assert abs(L.theory_success(3, "L", k) - 1) < 1e-12
    for k, v in ref.items():
        assert abs(L.theory_success(3, "L", k) / v - 1) < 1e-9, (k, L.theory_success(3, "L", k), v)
