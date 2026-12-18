import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rootpipe.infer import load_checkpoint, predict_probability
from rootpipe.model import build_model
from rootpipe.synthetic import synthetic_plate


def test_predict_probability_covers_whole_odd_sized_image(tmp_path):
    cfg = {"base": 8, "depth": 3, "dropout": 0.0}
    path = tmp_path / "m.pt"
    torch.save({"model_state": build_model(**cfg).state_dict(), "model_config": cfg}, path)
    model = load_checkpoint(path, device="cpu")
    image, _ = synthetic_plate(size=150, seed=3)
    prob = predict_probability(model, image[:140, :133], patch=64, overlap=16)
    assert prob.shape == (140, 133)
    assert np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1
