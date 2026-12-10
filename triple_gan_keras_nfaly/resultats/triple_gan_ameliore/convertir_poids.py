"""Recharge en Keras les poids de notre Triple-GAN amélioré, appris en PyTorch.

Usage : python resultats/triple_gan_ameliore/convertir_poids.py <racine du dépôt du projet>

Aucun apprentissage ici. Le script lit resultats/**/modeles.pt et resultats.json de l'apprentissage PyTorch,
recopie C (3 graines, plus l'ablation sans R_P) et G (graine 0) dans les mêmes réseaux écrits en Keras,
vérifie que l'erreur de test est celle mesurée à l'apprentissage, puis écrit :
    C_<graine>.weights.h5, C_sans_RP.weights.h5, G_0.weights.h5, experiences.json
"""
import json
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import torch
import keras
from keras import layers

ICI = Path(__file__).resolve().parent
K, Z = 10, 100


# ---- architectures : copie conforme de la section 6 du notebook
def classifieur_ameliore():
    def bloc(n, noyau):
        return [layers.Conv2D(n, noyau, padding="same"), layers.BatchNormalization(epsilon=1e-5), layers.LeakyReLU(0.1)]
    return keras.Sequential([
        keras.Input((28, 28, 1)), layers.GaussianNoise(0.15),
        *bloc(32, 5), layers.MaxPooling2D(), layers.Dropout(0.25),
        *bloc(64, 3), *bloc(64, 3), layers.MaxPooling2D(), layers.Dropout(0.25),
        *bloc(128, 3), layers.GlobalAveragePooling2D(), layers.Dropout(0.5),
        layers.Dense(K)], name="C_ameliore")


def generateur_ameliore():
    z, y = keras.Input((Z,)), keras.Input((K,))
    h = z
    for _ in range(2):
        h = layers.Dense(500)(layers.Concatenate()([h, y]))
        h = layers.Activation("softplus")(layers.BatchNormalization(epsilon=1e-5)(h))
    h = layers.Dense(784, activation="sigmoid")(layers.Concatenate()([h, y]))
    return keras.Model([z, y], layers.Reshape((28, 28, 1))(h), name="G_ameliore")


def copier(modele, etat, prefixes):
    """Recopie les couches à poids, dans l'ordre, depuis les préfixes du state_dict PyTorch."""
    couches = [c for c in modele.layers if c.weights and not isinstance(c, layers.GaussianNoise) and "dropout" not in c.name]
    assert len(couches) == len(prefixes), (len(couches), len(prefixes))
    for c, p in zip(couches, prefixes):
        w = etat[p + ".weight"].numpy()
        b = etat[p + ".bias"].numpy()
        if isinstance(c, layers.Conv2D):
            c.set_weights([w.transpose(2, 3, 1, 0), b])
        elif isinstance(c, layers.Dense):
            c.set_weights([w.T, b])
        else:                                                   # normalisation par lot
            c.set_weights([w, b, etat[p + ".running_mean"].numpy(), etat[p + ".running_var"].numpy()])
    return modele


def main(depot):
    res = Path(depot) / "resultats"
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = (x_test.astype("float32") / 255.0)[..., None]
    blocs = [1, 4, 5, 8]                                        # indices des blocs convolutifs dans nn.Sequential
    noms_C = [f"reseau.{i}.{j}" for i in blocs for j in (0, 1)] + ["reseau.12"]
    noms_G = ["couche1", "norm1", "couche2", "norm2", "sortie"]
    sources = {f"C_{g}": res / "triple_gan" / f"graine_{g}" for g in range(3)}
    sources["C_sans_RP"] = res / "ablation_sans_RP" / "graine_0"
    for nom, dossier in sources.items():
        etat = torch.load(dossier / "modeles.pt", map_location="cpu", weights_only=True)
        C = copier(classifieur_ameliore(), etat["classifieur"], noms_C)
        err = 100 * float(np.mean(C.predict(x_test, batch_size=1000, verbose=0).argmax(1) != y_test))
        attendu = json.loads((dossier / "resultats.json").read_text(encoding="utf-8"))["erreur_test_finale"]
        print(f"{nom:10s} erreur de test Keras {err:.2f} % | à l'apprentissage {attendu:.2f} %")
        assert abs(err - attendu) < 0.015, "conversion incorrecte"
        C.save_weights(ICI / f"{nom}.weights.h5")
        if nom == "C_0":
            copier(generateur_ameliore(), etat["generateur"], noms_G).save_weights(ICI / "G_0.weights.h5")

    # Historiques et réglages de l'apprentissage, réunis dans un seul fichier (valeurs recopiées telles quelles)
    lire = lambda d: json.loads((res / d / "resultats.json").read_text(encoding="utf-8"))
    exp = {"source": "resultats/ de l'apprentissage en PyTorch (src/triple_gan.py)",
           "baseline": lire("baseline"),
           "triple_gan": [lire(f"triple_gan/graine_{g}") for g in range(3)],
           "sans_RP": lire("ablation_sans_RP/graine_0"),
           "diagnostic": {n: lire(f"diagnostic/{n}") for n in ("initial", "avec_paires_incoherentes", "final")}}
    (ICI / "experiences.json").write_text(json.dumps(exp, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
