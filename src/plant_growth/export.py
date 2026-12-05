"""Latih model pada seluruh data lalu ekspor ke ONNX (web, mobile, server).

<<<<<<< HEAD
Hasil: models/plant_growth.onnx, models/plant_growth.tflite (jika ada tensorflow), models/model_meta.json (+ salinan ke deploy/web/).
=======
Hasil: models/plant_growth.onnx, models/model_meta.json (+ salinan ke deploy/web/).
>>>>>>> e345c86fc5903be5e56abb26ce455f094d56843c
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from .data import FEATURES, TARGETS, muat
from .evaluate import evaluasi
from .model import bangun


def ekspor(csv, out_dir="models", web_dir="deploy/web"):
    df = muat(csv)
    X = df[FEATURES].values.astype(np.float32)
    model = bangun().fit(X, df[TARGETS].values)

    onx = convert_sklearn(model, initial_types=[("input", FloatTensorType([None, len(FEATURES)]))],
                          target_opset=17)
    out = Path(out_dir); out.mkdir(exist_ok=True, parents=True)
    (out / "plant_growth.onnx").write_bytes(onx.SerializeToString())

<<<<<<< HEAD
    try:  # TFLite opsional: butuh tensorflow
        from .tflite_export import ekspor_tflite
        ekspor_tflite(model, len(FEATURES), out / "plant_growth.tflite")
    except ImportError:
        print("tensorflow tidak terpasang: lewati ekspor TFLite")

=======
>>>>>>> e345c86fc5903be5e56abb26ce455f094d56843c
    ev = evaluasi(df).set_index("target")
    meta = {
        "features": FEATURES, "targets": TARGETS, "n_samples": int(len(df)),
        "ranges": {f: [float(df[f].min()), float(df[f].max())] for f in FEATURES},
        "r2": ev.round(4).to_dict(orient="index"),
        "catatan": "R2 in-sample bukan ukuran generalisasi; gunakan R2 CV/LOOCV.",
    }
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    if web_dir and Path(web_dir).exists():
        shutil.copy(out / "plant_growth.onnx", web_dir)
        shutil.copy(out / "model_meta.json", web_dir)
    return out / "plant_growth.onnx"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    print("Tersimpan:", ekspor(a.csv))
