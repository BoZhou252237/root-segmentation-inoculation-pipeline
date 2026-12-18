import numpy as np

from rootpipe.rsa import extract_rsa
from rootpipe.split_roots import split_roots
from rootpipe.synthetic import make_demo


def test_straight_root_length_and_tip():
    mask = np.zeros((300, 100), np.uint8)
    mask[20:260, 49:52] = 255  # 3 px wide vertical root
    rsa = extract_rsa(mask, seed_xy=(50, 20))
    assert rsa is not None
    assert abs(rsa["primary_length_px"] - 240) < 12
    assert abs(rsa["tip_x"] - 50) <= 2
    assert rsa["tip_y"] > 240


def test_lateral_root_is_not_the_primary():
    mask = np.zeros((300, 120), np.uint8)
    mask[20:280, 59:62] = 255      # main root, 260 px
    mask[120:124, 62:100] = 255    # side root running sideways
    rsa = extract_rsa(mask, seed_xy=(60, 20))
    assert abs(rsa["tip_x"] - 60) <= 3
    assert rsa["n_branches"] >= 2


def test_empty_mask_returns_none():
    assert extract_rsa(np.zeros((50, 50), np.uint8)) is None


def test_split_roots_keeps_each_plant_its_own_root():
    root, labels, truth = make_demo()
    plants = split_roots(root, labels)
    assert set(plants) == {1, 2, 3}
    for pid, mask in plants.items():
        assert mask.shape == root.shape
        assert (mask > 0).sum() > 100
        ys, xs = np.nonzero(mask)
        seed_x = np.nonzero(labels == pid)[1].mean()
        assert abs(np.median(xs) - seed_x) < 200  # the plant keeps the roots near its own seed


def test_demo_primary_length_close_to_truth():
    root, labels, truth = make_demo()
    plants = split_roots(root, labels)
    for pid, mask in plants.items():
        ys, xs = np.nonzero(labels == pid)
        rsa = extract_rsa(mask, seed_xy=(xs.mean(), ys.mean()))
        true_len = truth[pid][0]
        assert abs(rsa["primary_length_px"] - true_len) / true_len < 0.25
