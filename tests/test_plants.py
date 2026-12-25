import numpy as np

from rootpipe.plants import detect_plant_starts, labels_from_starts, plant_labels
from rootpipe.rsa import extract_rsa
from rootpipe.split_roots import split_roots
from rootpipe.synthetic import make_grid_demo


def _match(starts, truth, tol=25):
    """Number of true starts that have a detected start within tol px."""
    return sum(any(abs(x - t["start"][0]) < tol and abs(y - t["start"][1]) < tol for x, y, _ in starts) for t in truth)


def test_two_rows_are_found_and_every_plant_detected():
    root, truth = make_grid_demo(rows=2, per_row=8)
    starts = detect_plant_starts(root)
    assert {r for *_, r in starts} == {0, 1}
    assert _match(starts, truth) >= 15          # 16 plants, allow one miss
    assert len(starts) <= 17                    # and almost no false plants


def test_single_row_plate():
    root, truth = make_grid_demo(rows=1, per_row=5)
    starts = detect_plant_starts(root)
    assert {r for *_, r in starts} == {0}
    assert _match(starts, truth) == 5 and len(starts) == 5


def test_split_and_tip_per_plant_on_two_rows():
    root, truth = make_grid_demo(rows=2, per_row=6)
    labels, starts = plant_labels(root)
    plants = split_roots(root, labels)
    assert len(plants) == len(starts)
    good = 0
    for (x, y, _), (pid, mask) in zip(starts, plants.items()):
        rsa = extract_rsa(mask, seed_xy=(x, y), start_mode="seed")
        if rsa is None:
            continue
        t = min(truth, key=lambda t: abs(t["start"][0] - x) + abs(t["start"][1] - y))
        if abs(rsa["tip_x"] - t["tip"][0]) < 20 and abs(rsa["tip_y"] - t["tip"][1]) < 20:
            good += 1
    assert good >= 0.85 * len(truth)            # at least 10 of 12 tips found within 20 px


def test_seed_mask_overrides_detection():
    root, truth = make_grid_demo(rows=1, per_row=3)
    seed = np.zeros_like(root)
    for t in truth:
        x, y = t["start"]
        seed[y - 5 : y + 5, x - 5 : x + 5] = 1
    labels, starts = plant_labels(root, seed_mask=seed)
    assert len(starts) == 3 and labels.max() == 3


def test_empty_mask_gives_no_plants():
    assert detect_plant_starts(np.zeros((100, 100), np.uint8)) == []
    assert labels_from_starts(np.zeros((10, 10)), []).max() == 0


def test_flag_cut_tips_marks_tip_next_to_another_plants_start():
    from rootpipe.plants import flag_cut_tips

    starts = [(100, 10), (100, 500), (400, 10)]
    tips = [(105, 470), (100, 900), (400, 300)]  # plant 0 ends beside plant 1's start
    assert flag_cut_tips(tips, starts, max_dist=60).tolist() == [True, False, False]


def test_flag_cut_tips_single_plant_is_never_flagged():
    from rootpipe.plants import flag_cut_tips

    assert flag_cut_tips([(5, 5)], [(5, 5)], max_dist=100).tolist() == [False]
