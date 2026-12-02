import sys
sys.path.insert(0, ".")
from qrcalt.data import random_split


def test_random_disjoint_deterministic_split():
    lst = [f"d{i:05d}.com" for i in range(5000)]            # rank order
    te, tr, rest = random_split(lst, 3000, 200, seed=0)
    assert len(te) == 200 and len(tr) == 3000 and len(rest) == 1800
    assert not (set(te) & set(tr)) and not (set(te) & set(rest)) and not (set(tr) & set(rest))
    assert (te, tr, rest) == random_split(lst, 3000, 200, seed=0)      # reproducible
    assert te != random_split(lst, 3000, 200, seed=1)[0]
    for part in (te, tr):                                               # both spread over the whole rank range, not a head/tail block
        ranks = [int(d[1:6]) for d in part]
        assert min(ranks) < 500 and max(ranks) > 4500
    assert sorted(set(te) | set(tr) | set(rest)) == lst
    assert rest != sorted(rest)                                          # remainder is in random order
