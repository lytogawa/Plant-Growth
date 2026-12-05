# AI/ML Portfolio — Gatot Santoso, S.Kom., M.Kom.

Riset **Intelligent Control Systems, IoT, Machine Learning & Deep Learning** — Politeknik Manahijul Huda (POLMANDA); rekam jejak di Laboratorium IoT Telkom University Bandung & AIML Institute.

## Proyek 1 — Prediksi pertumbuhan anggrek pada sistem TIS (`notebooks/`, `src/plant_growth/`)

Prediksi lima target pertumbuhan plantlet (**Shoot, Root, NodeNum, ShootNum, CanopyArea**) dari lima fitur perlakuan: intensitas cahaya **Blue, Red, White, Far-red** dan konsentrasi **Sucrose**. Dataset: 66 sampel.

Notebook asli (`notebooks/Plant_Growth_new.ipynb`, output sudah dibersihkan) mencakup: Random Forest, KNN, MLP, SVR, Gradient Boosting, GRNN, stacking ensemble, tuning GridSearchCV, optimasi MLP dengan Genetic Algorithm dan PSO, serta uji pada dataset IoT sensor (37.922 baris).

### Catatan evaluasi (penting dibaca)
R² Gradient Boosting pada notebook (0,82–0,91) dihitung **pada data yang sama dengan data latih** (in-sample, 66 baris). Dengan 5-fold CV pada notebook yang sama, R² Gradient Boosting bernilai negatif untuk semua target, dan Random Forest/KNN/SVR/MLP juga rendah. Artinya, model belum terbukti generalisasi pada data baru; dengan sampel sekecil ini, hasil tersebut wajar dan sebaiknya dilaporkan apa adanya. Jalankan `evaluate.py` untuk melihat ketiga angka (in-sample, 5-fold, LOOCV) berdampingan:

```bash
python -m src.plant_growth.evaluate --csv data/data_growth_frontiers.csv
```

## Deploy ke web / mobile

Model diekspor ke **ONNX**, format netral yang jalan di browser, server, Android, dan iOS.

```bash
pip install -r requirements.txt
python -m src.plant_growth.export --csv data/data_growth_frontiers.csv
# -> models/plant_growth.onnx + models/model_meta.json (salinan otomatis ke deploy/web/)
```

| Target | Cara |
|---|---|
| **Web (tanpa server)** | Sajikan `deploy/web/` (`python -m http.server -d deploy/web`) atau aktifkan GitHub Pages dari folder itu. Inferensi berjalan di browser dengan `onnxruntime-web`. |
| **REST API** | `uvicorn deploy.api.app:app` lalu `POST /predict` dengan JSON `{"Blue":25,"Red":0,"White":25,"Far_red":0,"Sucrose":3}`. |
| **Android / iOS** | Pakai `plant_growth.onnx` dengan ONNX Runtime Mobile (input `float32 [1,5]`, output `float32 [1,5]` urutan: Shoot, Root, NodeNum, ShootNum, CanopyArea). Urutan fitur ada di `model_meta.json`. |

Konversi diuji otomatis: keluaran ONNX sama dengan scikit-learn (`tests/test_pipeline.py`). File model tidak disertakan di repo karena dataset asli tidak ikut di-commit; jalankan perintah ekspor di atas.

## Proyek lain (kerangka contoh)
- `src/fer_cnn/` — CNN Keras untuk emosi wajah FER2013 (48x48, 7 kelas).
- `src/nlp_sentiment/` — pembersih teks ulasan Indonesia tidak baku.

## Pengabdian & diseminasi
- 22 Juli 2026 — Narasumber webinar "AI, Coding dan Produktivitas Digital" (POLMANDA & STMIK DCI)
- Nov 2025 — Implementator AIoT TIS anggrek, Ayo Beraksi 2025 (Telkom Group, BISA TESA)
- 10 Jan 2025 — Alih teknologi charger USB tenaga surya, Desa Borobudur (PPM Universitas Telkom)

## Lisensi
MIT
