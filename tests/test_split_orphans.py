import numpy as np

from rootpipe.split_roots import split_roots


def _plate():
    """Plant 1 has a long root with a gap in it; plant 2 has a short root right next to the fragment."""
    root = np.zeros((200, 80), np.uint8)
    root[0:60, 9:12] = 255  # plant 1, upper part
    root[80:180, 29:32] = 255  # plant 1, lower part, cut off by the gap
    root[0:30, 44:47] = 255  # plant 2, short root
    labels = np.zeros(root.shape, np.int32)
    labels[0:5, 9:12] = 1
    labels[0:5, 44:47] = 2
    return root, labels


def test_fragment_below_a_gap_goes_back_to_its_own_root():
    root, labels = _plate()
    plants = split_roots(root, labels, close_radius=0)
    assert plants[1][150, 30] > 0, "the fragment should belong to plant 1"
    assert plants[2][150, 30] == 0


def test_every_root_pixel_is_assigned_once():
    root, labels = _plate()
    plants = split_roots(root, labels, close_radius=0)
    total = sum((m > 0).astype(int) for m in plants.values())
    assert total.max() == 1
    assert int(total.sum()) == int((root > 0).sum())
