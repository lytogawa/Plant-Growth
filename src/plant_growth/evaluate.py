"""Evaluasi jujur: R2 in-sample vs K-Fold vs Leave-One-Out.

R2 in-sample (model dilatih dan diuji pada data yang sama) hampir selalu tinggi
pada data kecil dan TIDAK mengukur kemampuan generalisasi.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict

from .data import FEATURES, TARGETS, muat


def evaluasi(df):
    X = df[FEATURES].values
    baris = []
    for t in TARGETS:
        y = df[t].values
        gb = lambda: GradientBoostingRegressor(random_state=42)
        in_sample = r2_score(y, gb().fit(X, y).predict(X))
        kf = r2_score(y, cross_val_predict(
            gb(), X, y, cv=KFold(5, shuffle=True, random_state=42)))
        loo = r2_score(y, cross_val_predict(gb(), X, y, cv=LeaveOneOut()))
        baris.append({"target": t, "R2 in-sample": in_sample,
                      "R2 5-fold CV": kf, "R2 LOOCV": loo})
    return pd.DataFrame(baris)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    print(evaluasi(muat(a.csv)).to_markdown(index=False, floatfmt=".4f"))
