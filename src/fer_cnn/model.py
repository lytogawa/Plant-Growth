from tensorflow.keras import layers, models

KELAS = ["Marah", "Jijik", "Takut", "Senang", "Sedih", "Terkejut", "Netral"]


def bangun_cnn():
    m = models.Sequential([
        layers.Input((48, 48, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(len(KELAS), activation="softmax"),
    ])
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m
