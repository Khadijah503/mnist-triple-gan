"""Fonctions communes : reproductibilité, évaluation, sauvegarde et figures."""

import json
import os
import random

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on enregistre directement les figures
import matplotlib.pyplot as plt
import numpy as np
import torch


def fixer_graine(graine: int) -> None:
    """Fixe toutes les sources d'aléatoire pour rendre une expérience rejouable."""
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    torch.cuda.manual_seed_all(graine)


def choisir_appareil() -> torch.device:
    """Utilise le GPU s'il existe (Colab), sinon le CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluer_precision(classifieur, x, y, appareil, taille_batch: int = 1000) -> float:
    """Renvoie la précision (en %) du classifieur sur (x, y)."""
    classifieur.eval()
    nb_corrects = 0
    for debut in range(0, len(x), taille_batch):
        x_batch = x[debut:debut + taille_batch].to(appareil)
        y_batch = y[debut:debut + taille_batch].to(appareil)
        nb_corrects += (classifieur(x_batch).argmax(dim=1) == y_batch).sum().item()
    classifieur.train()
    return 100.0 * nb_corrects / len(x)


@torch.no_grad()
def accord_generateur_classifieur(generateur, classifieur, appareil, nb_par_chiffre: int = 100) -> float:
    """Pourcentage d'images générées que C reconnaît comme le chiffre demandé à G.

    Si G ignore le label, ce score reste vers 10 % (le hasard). S'il dessine
    bien chaque chiffre, il s'approche de 100 %. Cela indique si les images de
    G sont assez bonnes pour servir d'exemples étiquetés (perte R_P).
    """
    generateur.eval()
    classifieur.eval()
    y = torch.arange(10, device=appareil).repeat_interleave(nb_par_chiffre)
    z = torch.randn(len(y), generateur.dim_bruit, device=appareil)
    predictions = classifieur(generateur(z, y)).argmax(dim=1)
    generateur.train()
    classifieur.train()
    return 100.0 * (predictions == y).float().mean().item()


def sauvegarder_json(contenu: dict, chemin: str) -> None:
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as fichier:
        json.dump(contenu, fichier, indent=2, ensure_ascii=False)


def tracer_courbes(historique: dict, chemin: str, debut_perte_pseudo=None) -> None:
    """Trace la précision de test et les pertes de D et G au fil des époques."""
    epoques = historique["epoque"]
    figure, (axe_precision, axe_pertes) = plt.subplots(1, 2, figsize=(11, 4))

    axe_precision.plot(epoques, historique["precision_test"], marker="o", markersize=3,
                       label="précision de C sur le test")
    if "accord_C_G" in historique:
        axe_precision.plot(epoques, historique["accord_C_G"], marker="s", markersize=3, linestyle=":",
                           label="images de G reconnues par C")
    axe_precision.set_xlabel("Époque")
    axe_precision.set_ylabel("%")
    axe_precision.set_title("Classifieur C et générateur G")
    axe_precision.legend(loc="lower right")
    axe_precision.grid(alpha=0.3)

    axe_pertes.plot(epoques, historique["perte_D"], label="D")
    axe_pertes.plot(epoques, historique["perte_G"], label="G")
    axe_pertes.set_xlabel("Époque")
    axe_pertes.set_title("Pertes adversariales moyennes")
    axe_pertes.legend()
    axe_pertes.grid(alpha=0.3)

    if debut_perte_pseudo is not None:
        for axe in (axe_precision, axe_pertes):
            axe.axvline(debut_perte_pseudo, color="grey", linestyle="--", linewidth=1)

    figure.tight_layout()
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    figure.savefig(chemin, dpi=150)
    plt.close(figure)


@torch.no_grad()
def grille_images_generees(generateur, chemin: str, appareil, nb_colonnes: int = 10, graine: int = 0) -> None:
    """Une ligne par chiffre, une colonne par bruit z (le même z sur toute la colonne).

    Ça permet de voir si G sépare bien le chiffre (la ligne) du style
    d'écriture (la colonne), comme dans la figure 3 de l'article.
    """
    generateur.eval()
    generateur_aleatoire = torch.Generator().manual_seed(graine)
    z = torch.randn(nb_colonnes, generateur.dim_bruit, generator=generateur_aleatoire)
    z = z.repeat(10, 1).to(appareil)
    y = torch.arange(10).repeat_interleave(nb_colonnes).to(appareil)
    images = generateur(z, y).cpu().numpy()
    generateur.train()

    figure, axes = plt.subplots(10, nb_colonnes, figsize=(nb_colonnes * 0.8, 8))
    for indice, axe in enumerate(axes.flat):
        axe.imshow(images[indice, 0], cmap="gray", vmin=0, vmax=1)
        axe.axis("off")
    figure.tight_layout(pad=0.1)
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    figure.savefig(chemin, dpi=120)
    plt.close(figure)
