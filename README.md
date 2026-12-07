# MNIST avec 100 labels : Triple-GAN

Projet de groupe : classer les chiffres de MNIST
alors qu'on ne connaît le label que de 100 images d'entraînement.
La méthode utilisée est **Triple-GAN** (Li et al., NIPS 2017). On la compare à une **baseline** :
le même CNN, entraîné uniquement sur les 100 images étiquetées.

## Organisation du dossier

```
Deep Learning Project/
├── README.md                     ce fichier
├── requirements.txt              bibliothèques Python nécessaires
├── src/                          tout le code
│   ├── donnees.py                chargement de MNIST, tirage des 100 labels (10 par classe)
│   ├── modeles.py                les 3 réseaux : Classifieur C, Generateur G, Discriminateur D
│   ├── outils.py                 graine, évaluation, sauvegarde JSON, figures
│   ├── baseline.py               baseline : CNN entraîné sur les 100 images seulement
│   └── triple_gan.py             entraînement de Triple-GAN
├── notebooks/
│   └── projet_mnist_triple_gan.ipynb   lance toutes les expériences (déjà exécuté, résultats visibles)
├── resultats/                    sorties des expériences (JSON, courbes, images, modèles)
├── rapport/
│   └── rapport.pdf               le rapport à envoyer
├── oral/
│   └── justification_des_choix.md   fiche pour défendre les choix à l'oral
├── references/
│   └── Li 17 Triple Generative Adversarial Nets.pdf
└── data/                         MNIST, téléchargé automatiquement au premier lancement
```

## Lancer les expériences

Tout se lance **depuis la racine du projet**, avec Python 3.12 et les bibliothèques de `requirements.txt`.

### Avec le notebook
Ouvrir `notebooks/projet_mnist_triple_gan.ipynb` et exécuter les cellules dans l'ordre.
Le notebook a déjà été exécuté en entier : les résultats et les figures sont visibles sans rien relancer.

### En ligne de commande
```bash
pip install -r requirements.txt

python src/triple_gan.py --rapide       # test de 3 mini-époques (vérifie que tout tourne)
python src/baseline.py                  # baseline, 5 graines
python src/triple_gan.py --graine 0 --dossier-sortie resultats/triple_gan/graine_0
python src/triple_gan.py --graine 0 --debut-perte-pseudo 10000 --dossier-sortie resultats/ablation_sans_RP/graine_0
```

## Durée
Sur un processeur sans GPU (Intel i3), une itération de Triple-GAN prend environ 0,6 seconde.
Une expérience complète (6 000 itérations) dure environ 1 h 15, et le notebook complet un peu moins de 6 heures.
Sur un GPU, ce serait beaucoup plus rapide.

## Résultats

Précision sur les 10 000 images de test, avec 100 labels :

| Méthode | Graines | Précision |
|---|---|---|
| Baseline (CNN sur 100 images) | 5 | 83,89 % ± 2,83 |
| Triple-GAN sans R_P | 1 | 97,84 % |
| Triple-GAN complet | 3 | 97,55 % ± 0,22 |

L'analyse complète est dans le rapport. Les fichiers bruts sont dans `resultats/*/resultats.json`.
