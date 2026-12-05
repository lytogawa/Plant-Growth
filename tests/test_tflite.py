import numpy as np
import pandas as pd
import pytest
tf = pytest.importorskip("tensorflow")
from src.plant_growth.data import FEATURES, TARGETS
from src.plant_growth.model import bangun
from src.plant_growth.tflite_export import ekspor_tflite


def test_tflite_sama_dengan_sklearn(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 50, (66, 5)).astype(np.float32)
    Y = np.stack([X.sum(1) * (i + 1) + rng.normal(0, 3, 66) for i in range(5)], 1)
    m = bangun().fit(X, Y)
    p = ekspor_tflite(m, 5, tmp_path / "m.tflite")
    it = tf.lite.Interpreter(model_path=str(p)); it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    for r in range(20):
        it.set_tensor(i, X[r:r + 1]); it.invoke()
        assert np.allclose(it.get_tensor(o)[0], m.predict(X[r:r + 1])[0], rtol=1e-3, atol=1e-2)
