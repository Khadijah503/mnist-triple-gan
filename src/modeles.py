"""Les trois réseaux de Triple-GAN : classifieur C, générateur G, discriminateur D.

Les architectures suivent l'esprit du code officiel de l'article pour MNIST
(G et D sont des perceptrons multicouches, C est un petit CNN), en version
un peu allégée pour pouvoir tourner sur un CPU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NB_CLASSES = 10
TAILLE_IMAGE = 28 * 28


class BruitGaussien(nn.Module):
    """Ajoute un bruit gaussien pendant l'entraînement uniquement.

    C'est une régularisation simple : le réseau ne peut pas s'appuyer sur des
    détails trop précis des quelques images qu'il a vues.
    """

    def __init__(self, ecart_type: float):
        super().__init__()
        self.ecart_type = ecart_type

    def forward(self, x):
        if self.training and self.ecart_type > 0:
            return x + self.ecart_type * torch.randn_like(x)
        return x


def bloc_convolution(canaux_entree: int, canaux_sortie: int, noyau: int) -> nn.Sequential:
    """Convolution + normalisation par batch + LeakyReLU."""
    return nn.Sequential(
        nn.Conv2d(canaux_entree, canaux_sortie, noyau, padding=noyau // 2),
        nn.BatchNorm2d(canaux_sortie),
        nn.LeakyReLU(0.1),
    )


class Classifieur(nn.Module):
    """C : prend une image et renvoie les logits des 10 chiffres.

    Le même réseau sert pour la baseline et pour Triple-GAN, ce qui rend la
    comparaison honnête : seule la méthode d'entraînement change.
    """

    def __init__(self):
        super().__init__()
        self.reseau = nn.Sequential(
            BruitGaussien(0.15),
            bloc_convolution(1, 32, 5),
            nn.MaxPool2d(2),                 # 28x28 -> 14x14
            nn.Dropout(0.25),
            bloc_convolution(32, 64, 3),
            bloc_convolution(64, 64, 3),
            nn.MaxPool2d(2),                 # 14x14 -> 7x7
            nn.Dropout(0.25),
            bloc_convolution(64, 128, 3),
            nn.AdaptiveAvgPool2d(1),         # moyenne globale -> vecteur de 128
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128, NB_CLASSES),
        )

    def forward(self, x):
        return self.reseau(x)


class Generateur(nn.Module):
    """G : prend un label y et un bruit z, et produit une image du chiffre y.

    Le label (en one-hot) est concaténé à l'entrée de chaque couche pour que
    l'information « quel chiffre dessiner » ne se perde pas en route.
    """

    def __init__(self, dim_bruit: int = 100, dim_cachee: int = 500):
        super().__init__()
        self.dim_bruit = dim_bruit
        self.couche1 = nn.Linear(dim_bruit + NB_CLASSES, dim_cachee)
        self.norm1 = nn.BatchNorm1d(dim_cachee)
        self.couche2 = nn.Linear(dim_cachee + NB_CLASSES, dim_cachee)
        self.norm2 = nn.BatchNorm1d(dim_cachee)
        self.sortie = nn.Linear(dim_cachee + NB_CLASSES, TAILLE_IMAGE)

    def forward(self, z, y):
        y_onehot = F.one_hot(y, NB_CLASSES).float()
        h = F.softplus(self.norm1(self.couche1(torch.cat([z, y_onehot], dim=1))))
        h = F.softplus(self.norm2(self.couche2(torch.cat([h, y_onehot], dim=1))))
        image = torch.sigmoid(self.sortie(torch.cat([h, y_onehot], dim=1)))  # pixels dans [0, 1]
        return image.view(-1, 1, 28, 28)


class Discriminateur(nn.Module):
    """D : reçoit une paire (image, label) et renvoie un logit « paire réelle ».

    C'est la différence clé avec un GAN classique : D juge la cohérence entre
    l'image et le label, pas seulement l'image.
    """

    def __init__(self, tailles_cachees=(1000, 500, 250, 250, 250), bruit_entree: float = 0.3,
                 bruit_cache: float = 0.5):
        super().__init__()
        # Le bruit gaussien empêche D de devenir trop fort trop vite.
        self.bruit_entree = BruitGaussien(bruit_entree)
        self.bruit_cache = BruitGaussien(bruit_cache)
        self.couches = nn.ModuleList()
        dim_precedente = TAILLE_IMAGE
        for taille in tailles_cachees:
            self.couches.append(nn.Linear(dim_precedente + NB_CLASSES, taille))
            dim_precedente = taille
        self.sortie = nn.Linear(dim_precedente + NB_CLASSES, 1)

    def forward(self, x, y):
        y_onehot = F.one_hot(y, NB_CLASSES).float()
        h = self.bruit_entree(x.view(x.size(0), -1))
        for couche in self.couches:
            h = F.leaky_relu(couche(torch.cat([h, y_onehot], dim=1)), 0.2)
            h = self.bruit_cache(h)
        return self.sortie(torch.cat([h, y_onehot], dim=1)).squeeze(1)
