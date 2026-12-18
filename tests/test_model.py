import pytest

torch = pytest.importorskip("torch")

from rootpipe.model import build_model
from rootpipe.synthetic import synthetic_plate
from rootpipe.train import TrainConfig, split_images, train


def test_output_shape_and_divisibility_check():
    model = build_model(base=8, depth=3)
    x = torch.rand(2, 1, 64, 96)
    assert model(x).shape == (2, 1, 64, 96)
    with pytest.raises(ValueError):
        model(torch.rand(1, 1, 60, 64))


def test_split_is_by_image_and_disjoint():
    tr, va = split_images(10, 0.2, seed=1)
    assert len(va) == 2 and not set(tr) & set(va)


def test_training_smoke_runs_and_saves(tmp_path):
    pairs = [synthetic_plate(size=128, n_plants=3, seed=s) for s in range(5)]
    cfg = TrainConfig(epochs=2, batch_size=4, patch=64, stride=32, model={"base": 8, "depth": 3, "dropout": 0.0})
    out = tmp_path / "m.pt"
    history = train(pairs, cfg, out=out, device="cpu")
    assert len(history) == 2 and out.exists()
    assert all(h["train_loss"] == h["train_loss"] for h in history)  # not NaN


def test_group_split_keeps_each_group_on_one_side():
    groups = ["a"] * 4 + ["b"] * 4 + ["c"] * 4 + ["d"] * 4
    tr, va = split_images(16, 0.25, seed=0, groups=groups)
    assert not set(tr) & set(va)
    assert len(tr) + len(va) == 16 and len(va) >= 4
    assert not {groups[i] for i in tr} & {groups[i] for i in va}
