# Données, tirage des 100 labels et baselines supervisées (extrait du notebook exécuté).
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = (x_train.astype("float32") / 255.0)[..., None]  # (60000, 28, 28, 1)
x_test = (x_test.astype("float32") / 255.0)[..., None]
x_unlab = x_train                                         # images sans leurs labels
K = 10                                                    # nombre de classes
GRAINES = [0, 1, 2]

def tirage_labels(graine, n_par_classe=10):
    # 10 exemples étiquetés par classe, tirés au hasard
    rng = np.random.default_rng(graine)
    idx = np.concatenate([rng.choice(np.where(y_train == k)[0], n_par_classe, replace=False) for k in range(K)])
    return x_train[idx], y_train[idx]

def erreur_test(modele):
    # taux d'erreur (%) sur les 10 000 images de test
    proba = modele.predict(x_test, batch_size=1000, verbose=0)
    return 100 * np.mean(np.argmax(proba, 1) != y_test)

x_l, y_l = tirage_labels(0)
x_train.shape, x_test.shape, x_l.shape, np.bincount(y_l)

def mlp():
    return keras.Sequential([
        keras.Input((28, 28, 1)), layers.Flatten(),
        layers.Dense(512, activation="relu"), layers.Dropout(0.2),
        layers.Dense(512, activation="relu"), layers.Dropout(0.2),
        layers.Dense(K, activation="softmax")], name="MLP")

def cnn(augmentation=False):
    aug = [layers.RandomRotation(0.05), layers.RandomTranslation(0.1, 0.1), layers.RandomZoom(0.1)] if augmentation else []
    return keras.Sequential([
        keras.Input((28, 28, 1)), *aug,
        layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"), layers.Dropout(0.5),
        layers.Dense(K, activation="softmax")], name="CNN_aug" if augmentation else "CNN")

def entrainer_supervise(modele, x, y, epochs, lr=1e-3):
    modele.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return modele.fit(x, y, epochs=epochs, batch_size=32, verbose=0)
