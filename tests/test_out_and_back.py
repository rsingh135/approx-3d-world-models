import numpy as np

from w3d.eval import out_and_back as O


def test_palindrome_index():
    assert O.palindrome_index(4).tolist() == [0, 1, 2, 3, 2, 1, 0]


def test_reversed_actions_swap_opposites_and_align():
    # bits: 0 forward, 1 backward, 2 jump (no opposite)
    a = np.array([[1, 0, 0], [1, 0, 1], [0, 1, 0], [0, 0, 0]])
    r = O.reversed_actions(a, 4, pairs=[(0, 1)], drop=[2])
    # out: a[0..2]; back: frame f3 undoes a[2], f2 undoes a[1], f1 undoes a[0], f0 no keys
    assert r.tolist() == [
        [1, 0, 0],
        [1, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]


def test_scores_perfect_memory_and_gap_bins():
    n = 40
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (n, 8, 8, 3), dtype=np.uint8)
    gt = frames[O.palindrome_index(n)]
    rows = O.scores(gt.copy(), gt, n, bins=(0, 32, 64, 128))
    assert [r["n"] for r in rows] == [15, 16, 8]  # gaps 2-30, 32-62, 64-78
    assert all(r["psnr_self"] > 90 and r["psnr_gt"] > 90 for r in rows)
