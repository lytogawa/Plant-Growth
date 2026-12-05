import numpy as np
import pandas as pd
import onnxruntime as ort
from src.plant_growth.data import FEATURES, TARGETS, muat
from src.plant_growth.export import ekspor
from src.plant_growth.model import bangun
from src.nlp_sentiment.clean_text import bersihkan


def _csv(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.uniform(0, 50, (66, 5)), columns=FEATURES)
    for i, t in enumerate(TARGETS):
        df[t] = df[FEATURES].sum(axis=1) * (i + 1) + rng.normal(0, 3, 66)
    df["Shoot"] = df["Shoot"].map(lambda v: f"{v:.2f} ± 1,5".replace(".", ","))  # uji format ±
    p = tmp_path / "d.csv"; df.to_csv(p, index=False); return p


def test_onnx_sama_dengan_sklearn(tmp_path):
    p = _csv(tmp_path)
    onnx_path = ekspor(p, out_dir=tmp_path / "m", web_dir=None)
    df = muat(p)
    X = df[FEATURES].values.astype(np.float32)
    ref = bangun().fit(X, df[TARGETS].values).predict(X)
    got = ort.InferenceSession(str(onnx_path)).run(None, {"input": X})[0]
    assert got.shape == ref.shape
    assert np.allclose(got, ref, rtol=1e-3, atol=1e-2)


def test_bersihkan():
    assert bersihkan("Bagusss bgt!! gk lagi http://x.co") == "baguss banget tidak lagi"
