"""Chargement de MNIST et création du cadre semi-supervisé (100 labels).

On charge tout MNIST en mémoire sous forme de tenseurs (environ 200 Mo),
ce qui évite les DataLoader et rend l'entraînement plus rapide sur CPU.
"""

from dataclasses import dataclass

import torch
from torchvision import datasets


@dataclass
class DonneesSemiSupervisees:
    """Regroupe les trois ensembles utilisés dans le projet."""

    x_etiquete: torch.Tensor      # (100, 1, 28, 28) : les seules images dont on garde le label
    y_etiquete: torch.Tensor      # (100,)
    x_non_etiquete: torch.Tensor  # (60000, 1, 28, 28) : toutes les images d'entraînement, sans label
    x_test: torch.Tensor          # (10000, 1, 28, 28)
    y_test: torch.Tensor          # (10000,)


def charger_mnist(dossier: str = "data"):
    """Télécharge MNIST si besoin et renvoie les images en [0, 1] et les labels."""
    entrainement = datasets.MNIST(dossier, train=True, download=True)
    test = datasets.MNIST(dossier, train=False, download=True)

    x_train = entrainement.data.float().div(255).unsqueeze(1)
    x_test = test.data.float().div(255).unsqueeze(1)
    return x_train, entrainement.targets.clone(), x_test, test.targets.clone()


def choisir_exemples_etiquetes(y_train: torch.Tensor, nb_par_classe: int, graine: int) -> torch.Tensor:
    """Tire au hasard `nb_par_classe` indices pour chaque chiffre.

    On prend le même nombre d'exemples par classe (10 x 10 = 100), comme dans
    l'article. La graine fixe le tirage pour que l'expérience soit reproductible.
    """
    generateur = torch.Generator().manual_seed(graine)
    indices = []
    for chiffre in range(10):
        indices_chiffre = (y_train == chiffre).nonzero(as_tuple=True)[0]
        permutation = torch.randperm(len(indices_chiffre), generator=generateur)
        indices.append(indices_chiffre[permutation[:nb_par_classe]])
    return torch.cat(indices)


def preparer_donnees(nb_labels: int = 100, graine: int = 0, dossier: str = "data") -> DonneesSemiSupervisees:
    """Construit le cadre du projet : 100 images étiquetées, le reste sans label."""
    if nb_labels % 10 != 0:
        raise ValueError("nb_labels doit être un multiple de 10 (même nombre d'exemples par classe).")

    x_train, y_train, x_test, y_test = charger_mnist(dossier)
    indices = choisir_exemples_etiquetes(y_train, nb_labels // 10, graine)

    return DonneesSemiSupervisees(
        x_etiquete=x_train[indices],
        y_etiquete=y_train[indices],
        # On garde toutes les images comme non étiquetées (y compris les 100),
        # mais on n'utilise jamais leurs labels.
        x_non_etiquete=x_train,
        x_test=x_test,
        y_test=y_test,
    )
