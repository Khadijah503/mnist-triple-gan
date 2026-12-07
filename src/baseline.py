"""Baseline : le classifieur C entraîné uniquement sur les 100 images étiquetées.

C'est le point de comparaison demandé dans les consignes. On n'utilise
aucune image non étiquetée ici.

Utilisation (depuis la racine du projet) :
    python src/baseline.py
    python src/baseline.py --graines 0 1 2 3 4 --iterations 500
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from donnees import preparer_donnees
from modeles import Classifieur
from outils import choisir_appareil, evaluer_precision, fixer_graine, sauvegarder_json


def entrainer_baseline(donnees, nb_iterations: int, taux_apprentissage: float, appareil) -> Classifieur:
    """Entraîne C sur les 100 exemples, en un seul batch à chaque itération."""
    classifieur = Classifieur().to(appareil)
    optimiseur = torch.optim.Adam(classifieur.parameters(), lr=taux_apprentissage)
    x_etiquete = donnees.x_etiquete.to(appareil)
    y_etiquete = donnees.y_etiquete.to(appareil)

    classifieur.train()
    for _ in range(nb_iterations):
        perte = F.cross_entropy(classifieur(x_etiquete), y_etiquete)
        optimiseur.zero_grad()
        perte.backward()
        optimiseur.step()
    return classifieur


def lancer_baseline(graines=(0, 1, 2, 3, 4), nb_labels: int = 100, iterations: int = 500, lr: float = 1e-3,
                    sortie: str = "resultats/baseline/resultats.json") -> dict:
    """Une baseline par graine, puis moyenne et écart-type des précisions de test."""
    appareil = choisir_appareil()
    print(f"Appareil utilisé : {appareil}")

    precisions, durees = [], []
    for graine in graines:
        debut = time.time()
        fixer_graine(graine)
        donnees = preparer_donnees(nb_labels, graine)
        classifieur = entrainer_baseline(donnees, iterations, lr, appareil)
        precision = evaluer_precision(classifieur, donnees.x_test, donnees.y_test, appareil)
        precisions.append(precision)
        durees.append(time.time() - debut)
        print(f"graine {graine} : précision de test = {precision:.2f} %  ({durees[-1]:.0f} s)", flush=True)

    moyenne, ecart_type = float(np.mean(precisions)), float(np.std(precisions))
    print(f"Baseline ({nb_labels} labels) : {moyenne:.2f} % ± {ecart_type:.2f}")

    resultats = {
        "methode": "baseline (CNN sur les exemples étiquetés uniquement)",
        "nb_labels": nb_labels,
        "iterations": iterations,
        "lr": lr,
        "appareil": str(appareil),
        "graines": list(graines),
        "precision_test_par_graine": precisions,
        "precision_test_moyenne": moyenne,
        "precision_test_ecart_type": ecart_type,
        "erreur_test_moyenne": 100 - moyenne,
        "duree_moyenne_par_graine_s": float(np.mean(durees)),
    }
    sauvegarder_json(resultats, sortie)
    return resultats


def main():
    parser = argparse.ArgumentParser(description="Baseline : CNN entraîné sur 100 labels seulement.")
    parser.add_argument("--graines", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="Une expérience par graine (tirage des 100 labels + initialisation).")
    parser.add_argument("--nb-labels", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sortie", default="resultats/baseline/resultats.json")
    args = parser.parse_args()
    lancer_baseline(args.graines, args.nb_labels, args.iterations, args.lr, args.sortie)


if __name__ == "__main__":
    main()
