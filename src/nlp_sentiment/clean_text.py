import re

# Kamus kecil untuk contoh; perluas sesuai korpus ulasan.
SLANG = {"gk": "tidak", "ga": "tidak", "nggak": "tidak", "bgt": "banget",
         "yg": "yang", "tdk": "tidak"}


def bersihkan(teks: str) -> str:
    t = teks.lower()
    t = re.sub(r"http\S+|@\w+|#\w+", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)      # 'bagusss' -> 'baguss'
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(SLANG.get(k, k) for k in t.split())
