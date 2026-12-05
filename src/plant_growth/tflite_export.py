"""Ekspor model Gradient Boosting (pohon keputusan) ke TensorFlow Lite.

TFLite tidak punya operator pohon, jadi setiap pohon dikompilasi menjadi operasi
matriks (strategi "GEMM"). Hasilnya SAMA dengan scikit-learn (bukan aproksimasi):
    kondisi = (x @ A <= B)  ->  daun terpilih = (kondisi @ C == D)  ->  nilai = daun . E
Semua pohon dan semua target dihitung dalam satu graf. Input float32 [1, n_fitur],
output float32 [1, n_target].
"""
import numpy as np


def _kompilasi_pohon(tree, n_fitur, lr):
    t = tree
    internal = [i for i in range(t.node_count) if t.children_left[i] != -1]
    daun = [i for i in range(t.node_count) if t.children_left[i] == -1]
    idx_i = {n: k for k, n in enumerate(internal)}
    A = np.zeros((n_fitur, len(internal)), np.float32)
    B = np.zeros(len(internal), np.float32)
    C = np.zeros((len(internal), len(daun)), np.float32)
    D = np.zeros(len(daun), np.float32)
    E = np.zeros(len(daun), np.float32)
    for n in internal:
        A[t.feature[n], idx_i[n]] = 1.0
        B[idx_i[n]] = t.threshold[n]

    def telusuri(n, jalur):  # jalur: [(node_internal, +1 kiri / -1 kanan)]
        if t.children_left[n] == -1:
            j = daun.index(n)
            for (m, arah) in jalur:
                C[idx_i[m], j] = arah
            D[j] = sum(1 for _, a in jalur if a == 1)
            E[j] = t.value[n][0][0] * lr
            return
        telusuri(t.children_left[n], jalur + [(n, 1)])
        telusuri(t.children_right[n], jalur + [(n, -1)])

    telusuri(0, [])
    return A, B, C, D, E


def _paket(model, n_fitur):
    """Kumpulkan semua pohon dari semua target, dipadatkan ke ukuran seragam."""
    daftar, init = [], []
    for est in model.estimators_:  # MultiOutputRegressor -> satu GBR per target
        init.append(float(est.init_.constant_[0][0]))
        for (tr,) in est.estimators_:
            daftar.append(_kompilasi_pohon(tr.tree_, n_fitur, est.learning_rate))
    n_target, n_pohon = len(model.estimators_), len(model.estimators_[0].estimators_)
    I = max(a[0].shape[1] for a in daftar)
    L = max(a[2].shape[1] for a in daftar)
    KT = len(daftar)
    A = np.zeros((n_fitur, KT, I), np.float32)
    B = np.zeros((KT, I), np.float32)
    C = np.zeros((KT, I, L), np.float32)
    D = np.full((KT, 1, L), -1.0, np.float32)   # -1: daun pengisi tidak pernah terpilih
    E = np.zeros((KT, 1, L), np.float32)
    for k, (a, b, c, d, e) in enumerate(daftar):
        i, l = a.shape[1], c.shape[1]
        A[:, k, :i], B[k, :i], C[k, :i, :l], D[k, 0, :l], E[k, 0, :l] = a, b, c, d, e
    return A.reshape(n_fitur, KT * I), B, C, D, E, np.array(init, np.float32), (n_target, n_pohon, I)


def ekspor_tflite(model, n_fitur, path):
    import tensorflow as tf
    A, B, C, D, E, init, (K, T, I) = _paket(model, n_fitur)
    A_, B_, C_, D_, E_, init_ = (tf.constant(v) for v in (A, B, C, D, E, init))

    class Graf(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec([1, n_fitur], tf.float32)])
        def __call__(self, x):
            kiri = tf.cast(tf.matmul(x, A_) <= tf.reshape(B_, [1, -1]), tf.float32)   # [1, KT*I]
            kiri = tf.transpose(tf.reshape(kiri, [1, K * T, I]), [1, 0, 2])            # [KT,1,I]
            cocok = tf.cast(tf.abs(tf.matmul(kiri, C_) - D_) < 0.5, tf.float32)         # [KT,1,L]
            nilai = tf.reduce_sum(cocok * E_, axis=[1, 2])                              # [KT]
            return tf.reshape(tf.reduce_sum(tf.reshape(nilai, [K, T]), axis=1), [1, K]) + init_

    g = Graf()
    conv = tf.lite.TFLiteConverter.from_concrete_functions(
        [g.__call__.get_concrete_function()], g)
    biner = conv.convert()
    with open(path, "wb") as f:
        f.write(biner)
    return path
