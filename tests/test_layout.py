import sys
sys.path.insert(0, ".")
import numpy as np, pytest, segno
from segno import DataOverflowError
from qrcalt import layout as L

REM = lambda v: 0 if v == 1 else 7 if v <= 6 else 0 if v <= 13 else 3 if v <= 20 else 4 if v <= 27 else 3 if v <= 34 else 0


def matrix(text, v, ec="L", mask=0):
    return np.array(segno.make(text, version=v, error=ec, mask=mask, mode="byte", micro=False, boost_error=False).matrix, dtype=np.uint8)


@pytest.mark.parametrize("v", (1, 3, 7, 10, 25, 40))
def test_geometry_vs_segno(v):
    lay = L.layout(v)
    ms = [matrix(t, v, "L", mk) for t, mk in (("a.com", 0), ("zzzzzz.org", 3), ("q-9.net", 5))]
    for m in ms[1:]:
        assert (m[lay["fn"]] == ms[0][lay["fn"]]).all()                    # finder / timing / alignment are text independent
        if v >= 7: assert (m[lay["version_info"]] == ms[0][lay["version_info"]]).all()
    assert ms[0][L.size_of(v) - 8, 8] == 1                                 # dark module
    for ec in "LMQH":
        total, data = L.codewords(v, ec)
        assert len(L.zigzag(v)) == total * 8 + REM(v)
        assert len(L.region_indices(v, ec, "dc")) == data * 8 and len(L.region_indices(v, ec, "ecc")) == (total - data) * 8
        assert len(L.region_indices(v, ec, "remainder")) == REM(v)
    assert len(L.region_indices(v, "L", "format")) == 30 and len(L.region_indices(v, "L", "version_info")) == (36 if v >= 7 else 0)


def test_encoding_region_sizes():
    assert len(L.region_indices(3, "L", "encoding")) == 598 and len(L.region_indices(2, "L", "encoding")) == 390


@pytest.mark.parametrize("v,ec", [(1, "L"), (3, "Q"), (10, "H"), (40, "M")])
def test_capacity_is_exact(v, ec):
    cap = L.capacity(v, ec)
    matrix("a" * cap, v, ec)
    with pytest.raises(DataOverflowError): matrix("a" * (cap + 1), v, ec)


def test_zigzag_reads_the_header_of_single_block_codes():
    for v in (1, 3, 5):
        m = matrix("hello-1.com", v)
        s = "".join(str(int(m[r, c]) ^ int((r + c) % 2 == 0)) for r, c in L.zigzag(v))
        assert s[:4] == "0100" and int(s[4:12], 2) == 11 and s[12:20] == format(ord("h"), "08b")


def test_reading_orders():
    n, a = 5, np.arange(25); sq = a.reshape(5, 5)
    assert list(L.change_order(a, n, 7)) == [sq[r][c] for c in range(n - 1, -1, -1) for r in range(n - 1, -1, -1)]
    assert list(L.change_order(a, n, 5)) == [sq[r][c] for c in range(n) for r in range(n - 1, -1, -1)]


def test_corruption_stays_in_region():
    rng = np.random.default_rng(0)
    b = matrix("example.com", 3).ravel(); fn = L.layout(3)["fn"].ravel()
    out = L.flip_bits(b, L.region_indices(3, "L", "encoding"), 20, rng)
    assert (out != b).sum() == 20 and not (out != b)[fn].any()
    out = L.flip_bits(b, L.region_indices(3, "L", "ecc"), 15, rng)
    assert set(np.flatnonzero(out != b)) <= set(L.region_indices(3, "L", "ecc"))
    out, un = L.burst_boxes(b, 3, "L", 10, rng, (3, 3), "force1")
    assert un == 0 and (out[fn] == b[fn]).all()
    assert L.burst_boxes(b, 3, "L", 500, rng)[1] > 0                         # impossible placements are reported, not raised
