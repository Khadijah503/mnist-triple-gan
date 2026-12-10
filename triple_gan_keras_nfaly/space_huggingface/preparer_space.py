"""Prépare les fichiers du Space à partir des poids appris dans le notebook.

À relancer après chaque réentraînement (ou changement d'architecture) :
    python space_huggingface/preparer_space.py --tirage 0

Ce script :
  1. reconstruit C et G avec EXACTEMENT les architectures du notebook ;
  2. charge les poids de resultats/tg_C_<tirage>.weights.h5 et tg_G_<tirage>.weights.h5 ;
  3. vérifie l'erreur de test de C sur MNIST (elle doit être celle du notebook) ;
  4. recopie les poids dans les mêmes réseaux écrits en PyTorch (modeles_torch.py), vérifie qu'ils
     donnent les mêmes prédictions et les enregistre dans modeles.pt (le Space gratuit n'accepte que PyTorch) ;
  5. enregistre 200 images de test MNIST (exemples.npz) pour l'onglet « images de test ».

Si vous changez d'architecture dans le notebook, recopiez ici les nouvelles fonctions
classifieur() et generateur() : c'est le seul endroit où le code des réseaux est nécessaire.
Le Space, lui, n'utilise que modeles_torch.py et modeles.pt.
"""
import argparse
import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import keras
from keras import layers

ICI = Path(__file__).resolve().parent
PROJET = ICI.parent
K, Z = 10, 100


# ---- architectures : copie conforme du notebook (cellule « Triple-GAN : architectures »)
def classifieur():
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tirage", type=int, default=0, help="tirage des 100 labels dont on prend les poids")
    parser.add_argument("--resultats", default=str(PROJET / "resultats"))
    args = parser.parse_args()
    res = Path(args.resultats)

    C, G = classifieur(), generateur()
    C.load_weights(res / f"tg_C_{args.tirage}.weights.h5")
    G.load_weights(res / f"tg_G_{args.tirage}.weights.h5")

    # Vérification : même erreur de test que dans le notebook
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = (x_test.astype("float32") / 255.0)[..., None]
    pred = C.predict(x_test, batch_size=1000, verbose=0).argmax(1)
    erreur = 100 * float(np.mean(pred != y_test))
    attendu = json.loads((res / "resultats.json").read_text(encoding="utf-8"))["Triple-GAN"][args.tirage]
    print(f"erreur de test de C : {erreur:.2f} % (notebook : {attendu:.2f} %)")
    assert abs(erreur - attendu) < 0.02, "les poids ne correspondent pas à l'architecture ou au notebook"

    # Accord générateur-classifieur : G dessine-t-il le chiffre demandé ?
    y = np.repeat(np.arange(K), 100)
    z = np.random.default_rng(0).standard_normal((len(y), Z)).astype("float32")
    x_g = G.predict(np.concatenate([z, np.eye(K, dtype="float32")[y]], 1), verbose=0)
    accord = 100 * float(np.mean(C.predict(x_g, verbose=0).argmax(1) == y))
    print(f"images de G reconnues par C : {accord:.1f} %")

    # Copie des poids Keras dans les réseaux PyTorch du Space, puis vérification
    import torch
    from modeles_torch import Classifieur, Generateur
    Ct, Gt = vers_torch_C(C, Classifieur()), vers_torch_G(G, Generateur())
    with torch.no_grad():
        logits_t = Ct(torch.from_numpy(x_test).permute(0, 3, 1, 2)).numpy()
        images_t = Gt(torch.from_numpy(np.concatenate([z, np.eye(K, dtype="float32")[y]], 1))).numpy()
    logits_k = C.predict(x_test, batch_size=1000, verbose=0)
    ecart_c = float(np.abs(logits_t - logits_k).max())
    ecart_g = float(np.abs(images_t - x_g[..., 0]).max())
    memes = float(np.mean(logits_t.argmax(1) == logits_k.argmax(1)))
    print(f"PyTorch contre Keras : écart max des scores {ecart_c:.1e}, des pixels {ecart_g:.1e}, "
          f"prédictions identiques {100 * memes:.2f} %")
    assert memes == 1.0 and ecart_c < 1e-3 and ecart_g < 1e-3, "la conversion vers PyTorch est fausse"
    torch.save({"C": Ct.state_dict(), "G": Gt.state_dict()}, ICI / "modeles.pt")

    idx = np.random.default_rng(1).choice(len(x_test), 200, replace=False)
    np.savez_compressed(ICI / "exemples.npz", x=(x_test[idx, ..., 0] * 255).astype("uint8"), y=y_test[idx])
    (ICI / "infos_modele.json").write_text(json.dumps(
        {"tirage": args.tirage, "erreur_test_pct": round(erreur, 2), "accord_G_C_pct": round(accord, 1)},
        indent=1), encoding="utf-8")
    print("écrit : modeles.pt, exemples.npz, infos_modele.json")


# ---- conversion Keras -> PyTorch
def _t(a):
    import torch
    return torch.from_numpy(np.ascontiguousarray(a))


def vers_torch_C(C, Ct):
    convs = [l for l in C.layers if isinstance(l, layers.Conv2D)]
    denses = [l for l in C.layers if isinstance(l, layers.Dense)]
    for kl, tl in zip(convs, [Ct.conv1, Ct.conv2]):
        w, b = kl.get_weights()                       # Keras : (h, l, entrée, sortie)
        tl.weight.data = _t(w.transpose(3, 2, 0, 1))  # PyTorch : (sortie, entrée, h, l)
        tl.bias.data = _t(b)
    for kl, tl in zip(denses, [Ct.dense1, Ct.dense2]):
        w, b = kl.get_weights()                       # Keras : (entrée, sortie) ; PyTorch : (sortie, entrée)
        tl.weight.data, tl.bias.data = _t(w.T), _t(b)
    return Ct.eval()


def vers_torch_G(G, Gt):
    denses = [l for l in G.layers if isinstance(l, layers.Dense)]
    bns = [l for l in G.layers if isinstance(l, layers.BatchNormalization)]
    for kl, tl in zip(denses, [Gt.dense1, Gt.dense2, Gt.dense3]):
        w, b = kl.get_weights()
        tl.weight.data, tl.bias.data = _t(w.T), _t(b)
    for kl, tl in zip(bns, [Gt.bn1, Gt.bn2]):
        gamma, beta, moyenne, variance = kl.get_weights()
        tl.weight.data, tl.bias.data = _t(gamma), _t(beta)
        tl.running_mean.data, tl.running_var.data = _t(moyenne), _t(variance)
    return Gt.eval()


if __name__ == "__main__":
    main()
