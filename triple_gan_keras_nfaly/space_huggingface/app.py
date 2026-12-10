"""Space Hugging Face : MNIST avec 100 labels, Triple-GAN (classifieur C et générateur G).

Trois onglets :
  1. dessiner un chiffre et le faire reconnaître par C ;
  2. tirer une image du jeu de test MNIST et comparer la prédiction au vrai label ;
  3. demander un chiffre au générateur G.

Les modèles ont été appris en Keras (notebook), puis recopiés à l'identique en PyTorch
(modeles_torch.py, poids dans modeles.pt) par preparer_space.py : le Space gratuit tourne sur
ZeroGPU, qui n'accepte que PyTorch et des calculs placés dans des fonctions @spaces.GPU.
"""
import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from modeles_torch import Classifieur, Generateur

try:
    import spaces                    # présent sur Hugging Face (ZeroGPU)
    sur_gpu = spaces.GPU(duration=10)
except ImportError:                  # en local : pas de ZeroGPU, tout tourne sur le processeur
    def sur_gpu(f):
        return f

ICI = Path(__file__).resolve().parent
K, Z = 10, 100

_poids = torch.load(ICI / "modeles.pt", map_location="cpu", weights_only=True)
C, G = Classifieur(), Generateur()
C.load_state_dict(_poids["C"])
G.load_state_dict(_poids["G"])
C.eval()
G.eval()
EXEMPLES = np.load(ICI / "exemples.npz")
INFOS = json.loads((ICI / "infos_modele.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ calculs (sur le GPU de ZeroGPU)
def _appareil():
    return "cuda" if torch.cuda.is_available() else "cpu"


@sur_gpu
@torch.no_grad()
def scores_C(x):
    """x : tableau (N, 28, 28) dans [0, 1] -> probabilités (N, 10)."""
    dev = _appareil()
    t = torch.from_numpy(np.asarray(x, dtype="float32"))[:, None].to(dev)
    return torch.softmax(C.to(dev)(t), 1).cpu().numpy()


@sur_gpu
@torch.no_grad()
def images_G(zy):
    """zy : tableau (N, 110) = [bruit z, chiffre one-hot] -> images (N, 28, 28) dans [0, 1]."""
    dev = _appareil()
    return G.to(dev)(torch.from_numpy(np.asarray(zy, dtype="float32")).to(dev)).cpu().numpy()


# ------------------------------------------------------------------ outils
def probabilites(x28):
    """x28 : tableau 28 x 28 dans [0, 1], trait blanc sur fond noir -> {chiffre: probabilité}."""
    p = scores_C(x28[None])[0]
    return {str(k): float(p[k]) for k in range(K)}


def agrandir(x28, taille=196):
    """Image 28 x 28 dans [0, 1] -> image PIL agrandie (pixels nets) pour l'affichage."""
    img = Image.fromarray((np.clip(x28, 0, 1) * 255).astype("uint8"))
    return img.resize((taille, taille), Image.NEAREST)


def vers_mnist(image):
    """Met un dessin au format MNIST : trait blanc sur fond noir, chiffre dans une boîte de 20 x 20,
    centré par son centre de masse dans une image de 28 x 28, pixels dans [0, 1].

    Sans cette étape, un dessin à la souris ne ressemble pas aux images d'apprentissage
    et le classifieur se trompe souvent."""
    if isinstance(image, dict):                       # valeur du Sketchpad : calques et image composite
        image = image.get("composite")
    if image is None:
        return None
    a = np.asarray(image).astype("float32")
    if a.ndim == 2:
        gris, alpha = a, np.full_like(a, 255.0)
    elif a.shape[2] == 4:
        gris, alpha = a[..., :3].mean(2), a[..., 3]
    else:
        gris, alpha = a[..., :3].mean(2), np.full(a.shape[:2], 255.0)
    # On pose le dessin sur un fond blanc, puis on inverse : l'encre devient blanche, le fond noir.
    sur_blanc = (alpha / 255.0) * gris + (1 - alpha / 255.0) * 255.0
    encre = 255.0 - sur_blanc
    if np.median(encre) > 127:                        # image fournie déjà en blanc sur noir : on ré-inverse
        encre = 255.0 - encre
    masque = encre > 40
    if not masque.any():
        return None
    lignes, colonnes = np.where(masque)
    boite = encre[lignes.min():lignes.max() + 1, colonnes.min():colonnes.max() + 1]
    h, w = boite.shape
    echelle = 20.0 / max(h, w)
    nh, nw = max(1, round(h * echelle)), max(1, round(w * echelle))
    petite = np.asarray(Image.fromarray(boite.astype("uint8")).resize((nw, nh), Image.LANCZOS), dtype="float32")
    x = np.zeros((28, 28), dtype="float32")
    haut, gauche = (28 - nh) // 2, (28 - nw) // 2
    x[haut:haut + nh, gauche:gauche + nw] = petite
    # Recentrage par le centre de masse, comme pour la construction de MNIST
    total = x.sum()
    if total > 0:
        ii, jj = np.indices(x.shape)
        di, dj = int(round(13.5 - (ii * x).sum() / total)), int(round(13.5 - (jj * x).sum() / total))
        x = np.roll(np.roll(x, di, axis=0), dj, axis=1)
    return np.clip(x / 255.0, 0, 1)


# ------------------------------------------------------------------ onglet 1 : dessin
def reconnaitre_dessin(dessin):
    x = vers_mnist(dessin)
    if x is None:
        return None, None
    return probabilites(x), agrandir(x)


# ------------------------------------------------------------------ onglet 2 : images de test MNIST
def image_de_test(indice):
    i = int(indice) % len(EXEMPLES["y"])
    x = EXEMPLES["x"][i].astype("float32") / 255.0
    p = probabilites(x)
    predit = max(p, key=p.get)
    vrai = int(EXEMPLES["y"][i])
    verdict = "correct" if int(predit) == vrai else "erreur"
    return agrandir(x), p, f"Vrai chiffre : **{vrai}** · prédit : **{predit}** ({verdict})"


def image_au_hasard():
    i = int(np.random.default_rng().integers(len(EXEMPLES["y"])))
    return (i, *image_de_test(i))


# ------------------------------------------------------------------ onglet 3 : générateur
def generer(chiffre, nombre, graine):
    nombre = int(nombre)
    z = np.random.default_rng(int(graine)).standard_normal((nombre, Z)).astype("float32")
    y = np.zeros((nombre, K), dtype="float32")
    y[:, int(chiffre)] = 1.0
    images = images_G(np.concatenate([z, y], 1))
    grille = np.concatenate([np.pad(im, 1, constant_values=0.25) for im in images], axis=1)
    img = Image.fromarray((grille * 255).astype("uint8"))
    return img.resize((img.width * 4, img.height * 4), Image.NEAREST)


def generer_tous(graine):
    """Une ligne par chiffre, le même bruit z dans chaque colonne : le label code le chiffre, z le style."""
    z = np.random.default_rng(int(graine)).standard_normal((8, Z)).astype("float32")
    zy = np.concatenate([np.tile(z, (K, 1)), np.repeat(np.eye(K, dtype="float32"), 8, axis=0)], 1)
    toutes = images_G(zy)                               # un seul appel au GPU pour les 80 images
    lignes = []
    for chiffre in range(K):
        ims = toutes[8 * chiffre:8 * chiffre + 8]
        lignes.append(np.concatenate([np.pad(im, 1, constant_values=0.25) for im in ims], axis=1))
    img = Image.fromarray((np.concatenate(lignes, 0) * 255).astype("uint8"))
    return img.resize((img.width * 3, img.height * 3), Image.NEAREST)


# ------------------------------------------------------------------ interface
INTRO = f"""
# MNIST avec seulement 100 labels : Triple-GAN

Projet d'apprentissage profond (M2 MLDS) : Aya El Yaouti, Khadidiatou Diome, N'Faly Sylla.

Le classifieur a appris avec **100 images étiquetées** (10 par chiffre) et les 60 000 images de MNIST
**sans leur label**, grâce à Triple-GAN (Li et al., NIPS 2017). Modèle du tirage {INFOS['tirage']} :
**{str(INFOS['erreur_test_pct']).replace('.', ',')} % d'erreur** sur les 10 000 images de test ; le générateur
dessine le chiffre demandé dans **{str(INFOS['accord_G_C_pct']).replace('.', ',')} %** des cas.
"""

with gr.Blocks(title="MNIST 100 labels : Triple-GAN") as demo:
    gr.Markdown(INTRO)

    with gr.Tab("Dessiner un chiffre"):
        gr.Markdown("Dessinez **un seul chiffre**, assez grand, au centre du cadre, puis cliquez sur *Reconnaître*. "
                    "L'image de droite montre ce que voit réellement le réseau (format MNIST, 28 x 28 pixels).")
        with gr.Row():
            dessin = gr.Sketchpad(label="Votre chiffre", type="numpy", image_mode="RGBA",
                                  canvas_size=(280, 280),
                                  brush=gr.Brush(default_size=18, colors=["#000000"], color_mode="fixed"))
            with gr.Column():
                proba_dessin = gr.Label(num_top_classes=3, label="Prédiction du classifieur")
                vu_par_c = gr.Image(label="Ce que voit le réseau", height=200, width=200)
        bouton = gr.Button("Reconnaître", variant="primary")
        bouton.click(reconnaitre_dessin, dessin, [proba_dessin, vu_par_c])

    with gr.Tab("Images de test MNIST"):
        gr.Markdown("Des images du jeu de test, que le réseau n'a jamais vues pendant l'apprentissage.")
        indice = gr.State(0)
        with gr.Row():
            img_test = gr.Image(label="Image de test", height=200, width=200)
            with gr.Column():
                proba_test = gr.Label(num_top_classes=3, label="Prédiction du classifieur")
                verdict = gr.Markdown()
        tirer = gr.Button("Tirer une autre image", variant="primary")
        tirer.click(image_au_hasard, None, [indice, img_test, proba_test, verdict])
        demo.load(lambda: image_de_test(0), None, [img_test, proba_test, verdict])

    with gr.Tab("Générer des chiffres"):
        gr.Markdown("Le générateur reçoit un chiffre et un bruit aléatoire *z* : le chiffre fixe **quoi** dessiner, "
                    "le bruit fixe le **style** (épaisseur, inclinaison).")
        with gr.Row():
            chiffre = gr.Dropdown([str(k) for k in range(K)], value="7", label="Chiffre demandé")
            nombre = gr.Slider(1, 12, value=8, step=1, label="Nombre d'images")
            graine = gr.Number(value=0, precision=0, label="Graine du bruit z")
        images_g = gr.Image(label="Images générées")
        with gr.Row():
            gr.Button("Générer", variant="primary").click(generer, [chiffre, nombre, graine], images_g)
            gr.Button("Tous les chiffres (même style par colonne)").click(generer_tous, graine, images_g)

if __name__ == "__main__":
    # ssr_mode=False : le rendu côté serveur de Gradio (Node.js) fait tomber le Space
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), ssr_mode=False)
