# Triple-GAN : hyper-paramètres et architectures de C, G et D.
Z = 100                        # dimension du bruit z
ALPHA, ALPHA_P, W_U = 0.5, 0.1, 0.3
EPOCHS_TG = 40
SEUIL_RP = 10   # époque à partir de laquelle R_P est activée
BATCH = 100

def classifieur():
    # même architecture que le CNN de référence (section 2), avec du bruit en entrée et des logits en sortie
    return keras.Sequential([
        keras.Input((28, 28, 1)), layers.GaussianNoise(0.15),
        layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"), layers.Dropout(0.5),
        layers.Dense(K)], name="C")

def generateur():
    return keras.Sequential([
        keras.Input((Z + K,)),                                     # [z, y one-hot]
        layers.Dense(500), layers.BatchNormalization(), layers.Activation("softplus"),
        layers.Dense(500), layers.BatchNormalization(), layers.Activation("softplus"),
        layers.Dense(784, activation="sigmoid"), layers.Reshape((28, 28, 1))], name="G")

def discriminateur():
    x, y = keras.Input((28, 28, 1)), keras.Input((K,))
    h = layers.Concatenate()([layers.Flatten()(x), y])
    for n, bruit in [(1000, 0.3), (500, 0.5), (250, 0.5)]:
        h = layers.GaussianNoise(bruit)(h)
        h = layers.LeakyReLU(0.2)(layers.Dense(n)(h))
        h = layers.Concatenate()([h, y])                           # le label à chaque couche
    return keras.Model([x, y], layers.Dense(1)(h), name="D")      # logit de « paire réelle »
