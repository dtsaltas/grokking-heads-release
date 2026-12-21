"""S5 composition table checks (numpy only)."""
import numpy as np

from grokkit.groups import s5_table


def test_s5_is_a_group():
    c = s5_table()
    assert c.shape == (120, 120) and c.min() == 0 and c.max() == 119
    assert (c[0] == np.arange(120)).all() and (c[:, 0] == np.arange(120)).all()      # identity
    for i in range(120):                                                              # Latin square
        assert len(set(c[i])) == 120 and len(set(c[:, i])) == 120
    rng = np.random.default_rng(0)
    for _ in range(2000):                                                             # associativity
        a, b, d = rng.integers(0, 120, 3)
        assert c[c[a, b], d] == c[a, c[b, d]]


def test_s5_noncommutative():
    c = s5_table()
    frac_comm = (c == c.T).mean()
    assert 0.02 < frac_comm < 0.15        # most pairs do not commute (about 7/120 of pairs commute)


if __name__ == "__main__":
    for fn in (test_s5_is_a_group, test_s5_is_a_group, test_s5_noncommutative):
        fn(); print("PASS", fn.__name__)
