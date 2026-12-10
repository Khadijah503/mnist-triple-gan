# Mettre le projet en ligne sur Hugging Face Spaces

Ce dossier contient tout ce qu'il faut pour un Space Gradio : on dessine un chiffre et le classifieur
Triple-GAN le reconnaît, on parcourt des images de test, et on fait dessiner le générateur.

## 0. Contenu du dossier

| Fichier | Rôle | À envoyer sur le Space ? |
|---|---|---|
| `app.py` | l'interface Gradio (3 onglets) | oui |
| `requirements.txt` | dépendances : PyTorch, NumPy, Pillow | oui |
| `README.md` | en-tête lu par Hugging Face (titre, SDK Gradio 6.33, Python 3.12) | oui |
| `modeles_torch.py` | les réseaux C et G réécrits en PyTorch | oui |
| `modeles.pt` | les poids de C et G (4,5 Mo) | oui |
| `exemples.npz` | 200 images de test MNIST pour le 2ᵉ onglet | oui |
| `infos_modele.json` | tirage, erreur de test, accord G-C (affichés en haut de page) | oui |
| `preparer_space.py` | refait les fichiers ci-dessus à partir des poids du notebook | facultatif |
| `GUIDE_MISE_EN_LIGNE.md` | ce guide | non |

Pourquoi PyTorch alors que le projet est en Keras : sur un compte gratuit, un Space Gradio tourne
obligatoirement sur **ZeroGPU**, qui n'accepte que PyTorch. Les réseaux appris en Keras sont donc
recopiés à l'identique en PyTorch par `preparer_space.py`, qui vérifie que les deux versions donnent
les mêmes prédictions (100 % identiques ; écart maximal de 5·10⁻⁵ sur les scores).

Les modèles actuels viennent du **tirage 0** : 5,33 % d'erreur sur les 10 000 images de test
(vérifié par `preparer_space.py`, identique au notebook) ; le générateur dessine le chiffre demandé
dans 98,8 % des cas d'après le classifieur.

## 1. Tester en local (facultatif, 2 minutes)

Depuis le dossier `supervised_learning` :

```powershell
.venv\Scripts\python.exe -m pip install gradio
```

```powershell
.venv\Scripts\python.exe "Projet_DL_MNIST_100_labels\space_huggingface\app.py"
```

Ouvrir ensuite http://localhost:7860 dans le navigateur. `Ctrl+C` dans le terminal pour arrêter.

## 2. Créer le compte et le Space (sur le site)

1. Créer un compte sur https://huggingface.co (gratuit) et confirmer l'adresse e-mail.
2. Cliquer sur votre avatar, puis **New Space**.
3. Remplir :
   - **Space name** : par exemple `mnist-100-labels-triple-gan` ;
   - **License** : au choix (par exemple MIT) ;
   - **Select the Space SDK** : **Gradio**, modèle **Blank** ;
   - **Space hardware** : **ZeroGPU · Free** (sur un compte gratuit, CPU Basic est réservé à l'offre PRO) ;
   - **Visibility** : **Private** pour tester seul d'abord ; vous passerez en **Public** ensuite.
4. **Create Space**. Le Space est vide ; il attend les fichiers.

## 3. Envoyer les fichiers : deux méthodes

### Méthode A, la plus simple : par le navigateur

1. Dans le Space, onglet **Files**, bouton **+ Add file**, puis **Upload files**.
2. Glisser les 7 fichiers marqués « oui » dans le tableau ci-dessus. Si une version précédente
   contenait `classifieur.keras` et `generateur.keras`, les supprimer (ils ne servent plus).
   Le `README.md` du Space est remplacé par le nôtre : c'est voulu, il contient la configuration.
3. **Commit changes to main**.

### Méthode B : en ligne de commande

1. Créer un jeton : avatar, **Settings**, **Access Tokens**, **Create new token**, type **Write**.
   Copiez-le ; ne le collez jamais dans un fichier du projet ni dans une conversation.
2. Installer l'outil et se connecter (le jeton est demandé dans le terminal) :

```powershell
.venv\Scripts\python.exe -m pip install -U huggingface_hub
```

```powershell
.venv\Scripts\hf.exe auth login
```

3. Envoyer le dossier (remplacer `VOTRE_NOM` par votre nom d'utilisateur Hugging Face) :

```powershell
.venv\Scripts\hf.exe upload VOTRE_NOM/mnist-100-labels-triple-gan "Projet_DL_MNIST_100_labels\space_huggingface" . --repo-type=space --exclude "GUIDE_MISE_EN_LIGNE.md" --exclude "__pycache__/*"
```

`hf upload` gère seul les fichiers binaires (`.pt`, `.npz`). Un simple `git push` les refuserait
sans configuration supplémentaire ; c'est pour cela que cette méthode est préférable à git.

## 4. Vérifier que le Space démarre

1. Après l'envoi, l'en-tête du Space affiche **Building** (1 à 3 minutes), puis **Running**.
2. Onglet **App** : l'interface apparaît, avec 5,33 % d'erreur en haut de page.
3. Tester les trois onglets : dessiner un chiffre, tirer une image de test, générer un 7.
4. En cas d'erreur, l'onglet **Logs** (à côté de **App**) montre le message.
   Erreurs fréquentes :
   - `FileNotFoundError: modeles.pt` ou `No module named 'modeles_torch'` : un fichier n'a pas été envoyé ;
   - `No @spaces.GPU function detected` : l'ancien `app.py` (version Keras) est encore en place ;
   - la ligne `failed call to cuInit` dans les logs est sans gravité.
5. Quand tout fonctionne : **Settings**, **Change Space visibility**, **Public**, puis partager l'adresse
   `https://huggingface.co/spaces/VOTRE_NOM/mnist-100-labels-triple-gan`.

À savoir : un Space gratuit s'endort après environ 48 h sans visite. La première personne qui l'ouvre
ensuite attend une minute qu'il se réveille ; ce n'est pas une panne.

## 5. Après un réentraînement ou un changement de modèle

On n'entraîne jamais sur le Space : on entraîne dans le notebook (Colab de préférence), puis on remplace
les fichiers des modèles.

1. **Si l'architecture change** : recopier les nouvelles fonctions `classifieur()` et `generateur()`
   du notebook dans `preparer_space.py`, réécrire les mêmes réseaux dans `modeles_torch.py` et adapter
   la copie des poids (`vers_torch_C`, `vers_torch_G`) ; le script vérifie l'équivalence. Rien à changer dans `app.py` tant que C prend une image
   28 x 28 x 1 et que G prend `[z (100 valeurs), chiffre one-hot (10 valeurs)]`.
2. **Réentraîner** dans le notebook avec `FORCER_ENTRAINEMENT = True`. Les poids sont écrits dans
   `resultats/tg_C_<tirage>.weights.h5` et `resultats/tg_G_<tirage>.weights.h5`
   (sur Colab : `MyDrive/MNIST100_TripleGAN/resultats`, à recopier dans le dossier `resultats/` du projet).
3. **Refaire les fichiers du Space**, en choisissant le tirage voulu :

```powershell
.venv\Scripts\python.exe "Projet_DL_MNIST_100_labels\space_huggingface\preparer_space.py" --tirage 0
```

   Le script recalcule l'erreur de test et s'arrête si elle diffère de celle du notebook, ou si la
   version PyTorch ne donne pas les mêmes prédictions que la version Keras. Il a besoin de TensorFlow
   et de PyTorch (`pip install torch --index-url https://download.pytorch.org/whl/cpu`).
4. **Renvoyer** `modeles.pt` et `infos_modele.json` (méthode A ou B).
   Le Space se reconstruit seul.

Notre Triple-GAN amélioré est déjà en PyTorch : pour le montrer dans la démonstration, il suffit d'adapter
`modeles_torch.py` à ses réseaux et de charger son fichier `.pt`.
