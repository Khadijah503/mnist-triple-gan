# Fiche oral : défendre ses choix

Pour chaque choix : **ce que j'ai fait**, puis **pourquoi**. À la fin, les questions qu'on risque de me poser.

---

## 1. Le cadre du projet

**100 labels, tirés à 10 par classe.**
Pourquoi équilibré ? Avec un tirage au hasard pur, une classe peut n'avoir que 4 exemples et une autre 16. On mesurerait alors surtout la chance du tirage. L'article fait pareil, donc mes chiffres restent comparables aux siens.

**Les 60 000 images servent de données non étiquetées.**
Leurs labels ne sont jamais utilisés pour entraîner. Le fichier `donnees.py` ne renvoie que les 100 labels choisis.

**Métrique : précision (et erreur = 100 − précision) sur les 10 000 images de test.**
Les classes de MNIST sont équilibrées, donc la précision suffit, pas besoin de F1. L'article donne l'erreur, je donne les deux.

**Modèle final = celui de la dernière époque.**
Prendre la meilleure époque *sur le test*, ce serait régler le modèle avec le test, donc tricher. Je n'ai pas d'ensemble de validation non plus : 10 000 images de validation étiquetées, ce ne serait plus « 100 labels ».

**Plusieurs graines.**
Avec 100 labels, les résultats changent beaucoup selon le tirage. Une moyenne et un écart-type sont plus honnêtes qu'un seul chiffre.

---

## 2. La baseline

**Même CNN que le classifieur de Triple-GAN.**
Comme ça, la comparaison mesure l'effet de la *méthode*, pas de l'architecture.

**CNN : conv 5×5 (32), conv 3×3 (64) ×2, conv 3×3 (128), BatchNorm, LeakyReLU, max-pooling, moyenne globale, dropout, bruit gaussien.**
- Les convolutions exploitent la structure locale des images, bien mieux qu'un MLP.
- Le réseau est petit, parce qu'avec 100 images un gros réseau sur-apprend encore plus.
- Dropout et bruit gaussien sont des régularisations simples contre le sur-apprentissage.

**500 itérations, Adam, lr = 10⁻³, un seul batch de 100 images.**
Avec 100 images, le réseau les apprend vite par cœur. Continuer plus longtemps ne change presque rien. Adam avec 10⁻³ est le réglage standard qui marche sans ajustement.

---

## 3. Pourquoi Triple-GAN

- C'est une méthode **générative**, dans l'esprit du cours 6 (réseaux génératifs).
- Le générateur **sert vraiment** à classer : ses images deviennent des exemples d'entraînement étiquetés pour C (perte R_P).
- L'article annonce **0,91 % d'erreur** avec 100 labels, et il a une vraie justification théorique.

**Ce qu'il corrige par rapport aux GAN semi-supervisés à 2 joueurs (Improved-GAN, CatGAN) :**
1. Dans ces GAN, un seul réseau D doit à la fois détecter les fausses images et classer. Les deux rôles se contredisent : si G est parfait, D doit rejeter ses images (rôle de discriminateur) tout en les classant avec confiance (rôle de classifieur).
2. D ignore les labels, donc G ne peut pas choisir le chiffre qu'il dessine.

**Triple-GAN :** C classe, G génère, D juge des **paires (image, label)**.

---

## 4. Les pertes, une par une

| Terme | Qui | Rôle |
|---|---|---|
| Perte adversariale de D | D | Dire 1 aux vraies paires, 0 aux paires de C et de G |
| R_L (entropie croisée sur les 100 labels) | C | Apprentissage supervisé. Garantit aussi que l'équilibre est unique (théorème 3.3) |
| Perte adversariale (REINFORCE) | C | Produire des paires (x, ŷ) que D accepte, donc cohérentes |
| Perte de confiance | C | Prédictions nettes sur les images sans label, et équilibrées entre les classes |
| R_P (entropie croisée sur les images de G) | C | Utiliser les images générées comme exemples étiquetés en plus |
| Perte adversariale de G | G | Générer des images que D accepte avec leur label |

**α = 1/2** : même poids pour les paires de C et celles de G, comme dans l'article.

**Pourquoi R_L est indispensable (question théorique probable) :**
Sans R_L, l'équilibre est seulement `p = ½·p_c + ½·p_g`. Le mélange est bon, mais C et G pris séparément ne le sont pas forcément. Avec R_L, on obtient `p = p_c = p_g` : les deux sont bons.

**Pourquoi R_P ne change pas l'équilibre :**
Minimiser R_P revient à minimiser KL(p_g ‖ p_c). Or à l'équilibre p_g = p_c, donc la KL vaut 0. Ajouter une divergence entre deux lois qui doivent être égales ne déplace pas l'optimum (corollaire 3.3.1).

**Pourquoi R_P n'est activée qu'après l'époque 10 (2 000 itérations) :**
Au début, G produit du bruit. Apprendre à C que « ce bruit est un 3 » le dégraderait. On attend que G génère de vrais chiffres.

**Pourquoi REINFORCE :**
ŷ est discret (argmax), donc on ne peut pas faire passer le gradient de D vers C. REINFORCE donne quand même une estimation du gradient : ∇log p_c(ŷ|x) · log(1 − D(x, ŷ)). On prend le label le plus probable (comme l'article) plutôt qu'un label tiré au hasard, ce qui réduit la variance.

**Pourquoi la perte de confiance a deux termes :**
L'entropie seule peut pousser C à tout mettre dans une seule classe (il serait très « confiant »). Le terme d'équilibre force la prédiction moyenne du batch à rester proche de 1/10 pour chaque classe.

**Pourquoi des paires pseudo-étiquetées comme « vraies » pour D :**
Avec 100 vraies paires seulement, D les apprendrait par cœur et rejetterait tout le reste. G finirait alors par recopier ces 100 images (*mode collapse*). Mélanger des paires (image sans label, label prédit par C) dans les « vraies » paires évite ça. C'est la première astuce de la section 4 de l'article.

**Pourquoi des paires incohérentes (vraie image, mauvais chiffre) pour D :**
Pendant nos essais, G ignorait complètement le chiffre demandé : toutes les lignes de la grille d'images étaient identiques. La raison : avec l'astuce précédente, D voit les mêmes paires (image sans label, chiffre prédit par C) tantôt comme vraies, tantôt comme fausses. Il apprend donc seulement à séparer vraies et fausses images, sans vérifier le chiffre. En lui montrant des vraies images avec un mauvais chiffre à rejeter, on l'oblige à regarder la cohérence image/chiffre, et G reçoit enfin un signal sur le chiffre. C'est l'idée du « matching-aware discriminator » de Reed et al. (2016). Ce n'est pas dans l'article Triple-GAN : il faut le dire clairement.

**L'indicateur « images de G reconnues par C » :**
À chaque époque, on demande à G 100 images de chaque chiffre et on regarde combien C en reconnaît correctement. Vers 10 % : G ignore le chiffre (hasard). Proche de 100 % : G dessine bien le chiffre demandé. C'est ce qui nous dit si R_P peut être activée sans danger.

**Pourquoi le taux d'apprentissage baisse sur la seconde moitié :**
On garde le modèle de la dernière époque. Si le taux reste élevé, la précision oscille d'une époque à l'autre, et le résultat final dépendrait du hasard du moment où on s'arrête. En le faisant baisser, le modèle se stabilise. Le code officiel fait aussi baisser le taux d'apprentissage.

**Perte « non saturante » pour G (−log D au lieu de log(1 − D)) :**
Au début, D rejette facilement les images de G : log(1 − D) est alors plat et donne des gradients quasi nuls. −log D a le même optimum mais donne des gradients forts quand G est mauvais. C'est l'astuce de Goodfellow et al. 2014.

---

## 5. Architectures et hyperparamètres

- **G** : MLP 500-500, softplus + BatchNorm, sortie sigmoïde (pixels dans [0, 1], comme les vraies images). Le label one-hot est **concaténé à chaque couche**, pour que l'information « quel chiffre » ne se perde pas.
- **D** : MLP 1000-500-250-250-250, LeakyReLU, label concaténé à chaque couche, **bruit gaussien** : 0,3 sur l'entrée et 0,2 après chaque couche cachée. Le bruit empêche D de devenir trop fort trop vite et de mémoriser.
- **Pourquoi 0,2 et pas 0,5 comme le code officiel** : le code officiel utilise aussi une normalisation des poids qui garde des activations assez grandes. Avec nos couches classiques, un bruit de 0,5 brouillait trop D, qui apprenait beaucoup plus lentement à vérifier le chiffre. Dans le diagnostic, avec 0,2, G dépasse 50 % de chiffres reconnus après 400 itérations, contre 700 avec 0,5.
- Ces deux architectures suivent le code officiel des auteurs pour MNIST.
- **Adam β₁ = 0,5 pour G et D** : réglage standard des GAN (DCGAN), qui rend l'entraînement plus stable que β₁ = 0,9.
- **lr = 3·10⁻⁴ pour G/D, 10⁻³ pour C** : l'article cherche le lr dans {3·10⁻⁴, 10⁻³}.
- **α_P = 0,1** : valeur de l'article (cherchée dans {0,1 ; 0,03}).
- **Un seul passage de C sur toutes les images du batch** (étiquetées, sans label, générées) : la BatchNorm voit ainsi toujours le même mélange, ce qui évite des statistiques différentes selon le type d'image.

---

## 6. Questions probables et réponses courtes

**« Pourquoi ne pas avoir pris la meilleure époque ? »**
Ce serait choisir le modèle avec le test, donc un résultat trop optimiste.

**« Vos résultats sont moins bons que l'article, pourquoi ? »**
Entraînement beaucoup plus court : 6 000 itérations sur CPU, soit environ 10 passages sur les 60 000 images, alors que l'article n'active R_P qu'après 200 ou 300 époques. Nous activons R_P beaucoup plus tôt, quand G dessine encore des chiffres imparfaits. Pas de recherche de paramètres (pas de validation étiquetée), pas de normalisation des poids dans D, et 3 graines au lieu de 10.

**« Est-ce que R_P (les images de G) aide vraiment C ? »**
Pas dans nos conditions. Sur la graine 0, sans R_P on obtient 97,84 %, avec R_P 97,27 %. Mais : une seule graine, et l'écart (0,57 point) est du même ordre que les oscillations d'une époque à l'autre (96,3 à 97,4 % sur les dix dernières époques). Ce qui est sûr : R_P améliore G (91,6 % d'images reconnues sans R_P, 98,4 % avec). Notre explication : R_P arrive trop tôt (après 2 000 itérations, l'article attend 200 ou 300 époques). Le gros du gain par rapport à la baseline vient donc du jeu entre C et D sur les images sans label et de la perte de confiance.

**« Pourquoi pas une simple augmentation de données ou du pseudo-labelling ? »**
Ce sont de bonnes pistes, souvent plus simples (FixMatch, par exemple). Mais le projet nous a semblé plus intéressant avec une méthode générative, qui produit aussi des images qu'on peut regarder.

**« Qu'est-ce qui se passe si D devient trop fort ? »**
G ne reçoit plus de gradient utile. Le bruit gaussien dans D et la perte non saturante de G limitent ce problème. On peut le repérer sur les courbes : la perte de D tomberait vers 0.

**« Que représente la perte de D (environ 1,00 à la fin) ? »**
Si D répondait 0,5 à tout, sa perte vaudrait 3 log 2 ≈ 2,08 : log 2 pour les vraies paires, 0,5·log 2 pour les paires de C, 0,5·log 2 pour celles de G, et log 2 pour les paires incohérentes. Avec 1,00, D fait mieux que le hasard sans gagner complètement, et la perte de G reste stable vers 1,5 : le jeu est équilibré.

**« Pourquoi la précision chute à l'époque 11 ? »**
C'est l'activation de R_P : C reçoit d'un coup 100 images générées de plus par itération, dont certaines sont mal dessinées. Le creux apparaît pour les trois graines (92,35 %, 92,52 %, 93,69 %) et C récupère en une ou deux époques.

**« Pourquoi c'est mieux qu'un GAN conditionnel classique ? »**
Un GAN conditionnel a besoin du label de toutes les images. Ici, C fournit des labels aux images qui n'en ont pas, et D peut quand même juger leurs paires.

---

## 7. Les chiffres à connaître

| Expérience | Graines | Précision sur le test |
|---|---|---|
| Baseline (CNN sur 100 images) | 5 | 83,89 % ± 2,83 (de 79,98 à 87,05 %) |
| Triple-GAN complet | 3 | 97,55 % ± 0,22 (97,27 / 97,58 / 97,80 %) |
| Triple-GAN sans R_P | 1 (graine 0) | 97,84 % |
| Article (Triple-GAN) | 10 | 99,09 % |

- L'erreur passe de 16,11 % (baseline) à 2,45 % (Triple-GAN) : environ six fois moins.
- Images de G reconnues par C à la fin : 98,9 % en moyenne sur les 3 graines.
- Diagnostic (1 500 itérations, sans R_P) : G reconnu 43,6 % avec le réglage initial, 89,0 % avec les paires incohérentes, 89,0 % avec le réglage final (mais appris plus vite).
- Temps sur le processeur (Intel i3, sans GPU) : baseline 97 s par graine ; Triple-GAN 75 min par graine ; une époque passe de 122 s à 164 s quand R_P est activée, car C traite 300 images au lieu de 200 ; notebook complet un peu moins de 6 heures.
