"""Muat & bersihkan dataset pertumbuhan plantlet (66 baris pada riset asli)."""
import pandas as pd

FEATURES = ["Blue", "Red", "White", "Far-red", "Sucrose"]
TARGETS = ["Shoot", "Root", "NodeNum", "ShootNum", "CanopyArea"]


def _angka(x):
    # '38,77 ± 8,101' -> 38.77
    if isinstance(x, str):
        return float(x.split("±")[0].replace(",", ".").strip())
    return x


def muat(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.split("(")[0].strip() for c in df.columns]
    for c in FEATURES + TARGETS:
        df[c] = df[c].map(_angka).astype(float)
    return df[FEATURES + TARGETS].dropna()
