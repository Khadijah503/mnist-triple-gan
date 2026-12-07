# Classer MNIST avec seulement 100 labels : des réseaux supervisés au Triple-GAN

Projet d'apprentissage profond (M2 MLDS). Ce dossier contient la version Keras / TensorFlow du travail de N'Faly Sylla, à côté de la version PyTorch du reste du dépôt. Auteurs : Aya El Yaouti, Khadidiatou Diome et N'Faly Sylla.

On dispose des 60 000 images d'apprentissage de MNIST, mais du label de 100 d'entre elles seulement (10 par chiffre). On compare des réseaux appris sur ces 100 exemples, un pré-apprentissage par auto-encodeur et Triple-GAN (Li et al., NIPS 2017).

| Méthode | Erreur de test (moyenne sur 3 tirages) |
|---|---|
| MLP | 21,52 % |
| CNN | 13,37 % |
| CNN + augmentation | 6,61 % |
| Auto-encodeur + fine-tuning | 25,25 % |
| **Triple-GAN (40 époques, CPU)** | **5,83 %** |

## Contenu

| Fichier | Rôle |
|---|---|
| `MNIST100_TripleGAN_….ipynb` | notebook exécuté, avec schémas, formules et interprétations |
| `MNIST100_TripleGAN_….html` | version web du notebook |
| `Rapport_MNIST100_TripleGAN_….pdf` | rapport au format article |
| `Presentation_MNIST100_TripleGAN_….pdf` | présentation |
| `resultats/` | poids appris (auto-encodeur, Triple-GAN) et historiques |
| `rapport/` | sources LaTeX, schémas TikZ et scripts d'extraction des figures |

## Exécuter le notebook

**En local.** Sans GPU, TensorFlow utilise tous les cœurs du processeur. Les poids de `resultats/` sont relus : seules les baselines sont réapprises (environ une demi-heure sur notre machine, 14 cœurs).

**Sous Colab.**

1. Ouvrir le notebook depuis GitHub (*Fichier > Ouvrir un notebook > GitHub*, en autorisant l'accès aux dépôts privés).
2. Activer le GPU : *Exécution > Modifier le type d'exécution > GPU*.
3. Pour réutiliser nos poids au lieu de réapprendre Triple-GAN, copier le dossier `resultats/` de ce dépôt dans `MyDrive/MNIST100_TripleGAN/resultats` sur Google Drive.
4. Exécuter tout. La première cellule demande l'accès à Google Drive, où les poids sont lus et enregistrés.

Pour tout réapprendre, mettre `FORCER_ENTRAINEMENT = True` dans la cellule de configuration.

## Recompiler le rapport et la présentation

Depuis `rapport/`, après exécution du notebook :

```
python figures/scripts/extract_dl.py
python figures/scripts/render_tikz.py
```

puis compiler `src/report.tex` et `src/deck.tex` avec LuaLaTeX.
