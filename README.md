# MNIST avec seulement 100 labels : Triple-GAN

Classer les 10 000 images de test de MNIST alors qu'on ne connaît le label que de **100 images** d'entraînement (10 par chiffre). Les 59 900 autres images sont utilisées sans label, en apprentissage semi-supervisé.

Méthode : **Triple-GAN** (Li et al., NIPS 2017), un classifieur, un générateur et un discriminateur appris ensemble, comparé à une baseline (le même CNN appris sur les 100 images seulement).

**Démo en ligne** : [dessiner un chiffre et le faire classer, ou générer des chiffres](https://huggingface.co/spaces/8sylla/mnist-100-labels-triple-gan)

Projet de groupe du Master 2 Machine Learning pour la Science des Données (Université Paris Cité), par Aya El Yaouti, Khadidiatou Diome et N'Faly Sylla.

## Aperçu

![Chiffres produits par le générateur, une ligne par classe demandée.](docs/captures/generes.jpg)
*Chiffres produits par le générateur, une ligne par classe demandée.*

![Les images de MNIST : seules 100 d’entre elles (10 par chiffre) ont un label.](docs/captures/exemples.jpg)
*Les images de MNIST : seules 100 d’entre elles (10 par chiffre) ont un label.*

![Entraînement : précision du classifieur et pertes adversariales au fil des époques.](docs/captures/courbes.jpg)
*Entraînement : précision du classifieur et pertes adversariales au fil des époques.*

![Diagnostic du générateur : part de ses chiffres reconnus par le classifieur, 43,6 % avec la version initiale contre 89 % avec la version améliorée.](docs/captures/diagnostic.jpg)
*Diagnostic du générateur : part de ses chiffres reconnus par le classifieur, 43,6 % avec la version initiale contre 89 % avec la version améliorée.*

![La démo en ligne sur Hugging Face : dessiner un chiffre pour le faire classer.](docs/captures/demo.jpg)
*La démo en ligne sur Hugging Face : dessiner un chiffre pour le faire classer.*

Plus de détails sur le [portfolio](https://khadijah503.github.io/#/projet/triplegan).

## Résultats

Précision sur les 10 000 images de test, avec 100 labels :

| Méthode | Graines | Précision |
|---|---|---|
| Baseline (CNN sur 100 images) | 5 | 83,89 % ± 2,83 |
| Triple-GAN sans R_P | 1 | 97,84 % |
| Triple-GAN complet | 3 | 97,55 % ± 0,22 |

Dans la version Keras du dossier [`triple_gan_keras_nfaly/`](triple_gan_keras_nfaly/), un Triple-GAN amélioré (classifieur plus profond, discriminateur qui rejette aussi les vraies images mal étiquetées) descend à **2,45 % d'erreur**.

**Stack** : Python, PyTorch, Keras / TensorFlow, NumPy, Matplotlib, Gradio (démo).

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
└── data/                         MNIST, téléchargé automatiquement (non versionné)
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

## Pour aller plus loin

L'analyse complète est dans le [rapport](rapport/rapport.pdf). Les résultats bruts sont dans `resultats/*/resultats.json`. Les données MNIST sont téléchargées automatiquement au premier lancement.
