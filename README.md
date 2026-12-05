# AI/ML Portfolio — Gatot Santoso, S.Kom., M.Kom.

Riset **Intelligent Control Systems, IoT, Machine Learning & Deep Learning**. Akademisi di Politeknik Manahijul Huda (POLMANDA); riset dikerjakan di Laboratorium IoT Telkom University Bandung dan AIML Institute.

## Proyek 1 — Tesis Magister, Telkom University: prediksi pertumbuhan anggrek pada sistem TIS (`notebooks/`, `src/plant_growth/`)

> Proyek ini dikerjakan sebagai **tesis magister di Telkom University (Bandung)**, bukan proyek Politeknik Manahijul Huda.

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
| **Android / iOS (TFLite)** | `models/plant_growth.tflite` (input `float32 [1,5]`, output `float32 [1,5]`: Shoot, Root, NodeNum, ShootNum, CanopyArea). Lihat contoh di bawah. |
| **Android / iOS (ONNX)** | Alternatif: `plant_growth.onnx` dengan ONNX Runtime Mobile, bentuk input/output sama. |

Konversi diuji otomatis: keluaran ONNX sama dengan scikit-learn (`tests/test_pipeline.py`). ### Model TFLite
Pohon keputusan tidak punya operator bawaan di TFLite, jadi `src/plant_growth/tflite_export.py` mengompilasi setiap pohon menjadi operasi matriks. Ini **bukan aproksimasi**: keluarannya sama dengan scikit-learn (diuji di `tests/test_tflite.py`). Model berukuran kecil (sekitar 230 KB) dan hanya memakai operator standar TFLite. Ekspor TFLite butuh `tensorflow`; tanpa itu skrip hanya menghasilkan ONNX.

Android (Kotlin, dependensi `org.tensorflow:tensorflow-lite`):
```kotlin
val interpreter = Interpreter(loadModelFile("plant_growth.tflite"))
val input = arrayOf(floatArrayOf(25f, 0f, 25f, 0f, 3f))   // Blue, Red, White, Far-red, Sucrose
val output = Array(1) { FloatArray(5) }                    // Shoot, Root, NodeNum, ShootNum, CanopyArea
interpreter.run(input, output)
```
iOS (Swift, pod `TensorFlowLiteSwift`):
```swift
let interpreter = try Interpreter(modelPath: path)
try interpreter.allocateTensors()
try interpreter.copy(Data(bytes: [25, 0, 25, 0, 3] as [Float32], count: 20), toInputAt: 0)
try interpreter.invoke()
let hasil = try interpreter.output(at: 0).data   // 5 nilai Float32
```
Untuk Flutter/React Native, gunakan paket TFLite masing-masing dengan file yang sama. Mulai dengan nilai fitur dalam rentang data latih (`model_meta.json`), karena model pohon tidak mengekstrapolasi.

File model tidak disertakan di repo karena dataset asli tidak ikut di-commit; jalankan perintah ekspor di atas.

## Proyek lain (kerangka contoh)
- `src/fer_cnn/` — CNN Keras untuk emosi wajah FER2013 (48x48, 7 kelas).
- `src/nlp_sentiment/` — pembersih teks ulasan Indonesia tidak baku.

## Pengabdian & diseminasi
- 22 Juli 2026 — Narasumber webinar "AI, Coding dan Produktivitas Digital" (POLMANDA & STMIK DCI)
- Nov 2025 — Implementator AIoT TIS anggrek, Ayo Beraksi 2025 (Telkom Group, BISA TESA)
- 10 Jan 2025 — Alih teknologi charger USB tenaga surya, Desa Borobudur (PPM Universitas Telkom)

## Lisensi
MIT
