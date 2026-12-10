---
title: MNIST 100 labels Triple-GAN
emoji: ✏️
colorFrom: gray
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Classifieur et générateur Triple-GAN appris avec 100 labels
---

# MNIST avec seulement 100 labels : Triple-GAN

Démonstration du projet d'apprentissage profond (M2 MLDS) d'Aya El Yaouti, Khadidiatou Diome et N'Faly Sylla.

Le classifieur a appris avec 100 images étiquetées de MNIST (10 par chiffre) et les 60 000 images
sans leur label, grâce à Triple-GAN (Li, Xu, Zhu et Zhang, *Triple Generative Adversarial Nets*, NIPS 2017).

- **Dessiner un chiffre** : le classifieur donne les probabilités des 10 chiffres.
- **Images de test MNIST** : des images jamais vues pendant l'apprentissage, avec le vrai label.
- **Générer des chiffres** : le générateur dessine le chiffre demandé ; le bruit *z* fixe le style.

Les réseaux ont été appris en Keras, puis recopiés à l'identique en PyTorch (`modeles_torch.py`,
poids dans `modeles.pt`) pour tourner sur ZeroGPU ; `preparer_space.py` vérifie que les deux versions
donnent les mêmes prédictions.
