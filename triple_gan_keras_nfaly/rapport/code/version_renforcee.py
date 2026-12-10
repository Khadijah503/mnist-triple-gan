# Version renforcée : classifieur et générateur (poids recopiés de l'implémentation PyTorch du groupe).
def classifieur_renforce():
    # 4 convolutions avec normalisation par lot, puis moyenne globale : peu de paramètres, mais plus profond
    def bloc(n, noyau):
        return [layers.Conv2D(n, noyau, padding="same"), layers.BatchNormalization(epsilon=1e-5), layers.LeakyReLU(0.1)]
    return keras.Sequential([
        keras.Input((28, 28, 1)), layers.GaussianNoise(0.15),
        *bloc(32, 5), layers.MaxPooling2D(), layers.Dropout(0.25),                 # 14x14
        *bloc(64, 3), *bloc(64, 3), layers.MaxPooling2D(), layers.Dropout(0.25),   # 7x7
        *bloc(128, 3), layers.GlobalAveragePooling2D(), layers.Dropout(0.5),       # 128
        layers.Dense(K)], name="C_renforce")

def generateur_renforce():
    z, y = keras.Input((Z,)), keras.Input((K,))
    h = z
    for _ in range(2):                                                             # le label à chaque couche
        h = layers.Dense(500)(layers.Concatenate()([h, y]))
        h = layers.Activation("softplus")(layers.BatchNormalization(epsilon=1e-5)(h))
    h = layers.Dense(784, activation="sigmoid")(layers.Concatenate()([h, y]))
    return keras.Model([z, y], layers.Reshape((28, 28, 1))(h), name="G_renforce")

# Dans la perte de D (PyTorch) : paires incohérentes, vraie image et mauvais label, à rejeter.
# y_incoherent = (y_reel + torch.randint(1, 10, y_reel.shape)) % 10
# d_incoherent = discriminateur(x_reel, y_incoherent)
# perte_d = perte_d + F.binary_cross_entropy_with_logits(d_incoherent, torch.zeros_like(d_incoherent))
