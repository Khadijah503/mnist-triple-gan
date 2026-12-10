# Brief

| Question | Réponse |
|---|---|
| Sujet | Prédiction des données MNIST avec uniquement 100 labels : baselines supervisées, auto-encodeur, Triple-GAN (Li et al., 2017) |
| Public (niveau, prérequis) | Enseignant et étudiants du M2 MLDS (apprentissage profond) |
| Objectif | Expliquer pourquoi 100 labels suffisent mal à un réseau supervisé, et comment Triple-GAN exploite les 60 000 images non étiquetées |
| Durée et nombre de diapositives | Environ 15 minutes, une quinzaine de diapositives |
| Profondeur technique | Intuition, fonctions de coût de l'article, extraits de code du notebook |
| Livrables | Notebook exécuté et sa version HTML, rapport A4 au format article, présentation (version projetée et version de lecture) |
| Ressources fournies | Sujet du projet, article « Triple Generative Adversarial Nets » (NIPS 2017) |
| Langue | Français |

## Informations manquantes

Aucun gabarit imposé pour le rapport ni pour la soutenance.

## Hypothèses retenues

- Entraînement sur CPU : Triple-GAN limité à 40 époques par tirage, contre plusieurs centaines dans l'article.
- Trois tirages des 100 labels (10 par classe) ; moyenne et écart-type rapportés.
- Le jeu de test sert uniquement à l'évaluation ; pour Triple-GAN on rapporte la dernière époque, sans sélection.
- Le classifieur de Triple-GAN a la même architecture que la baseline CNN, pour une comparaison équitable.
- La version renforcée (implémentation PyTorch du groupe) n'est pas réapprise : ses poids sont recopiés en Keras et son erreur de test est vérifiée.
- Rapport limité à 14 pages hors annexe, bibliographie comprise.
- Tous les nombres du rapport viennent de `figures/scripts/extract_dl.py`, lancé avant chaque compilation.
