"""Le classifieur C et le générateur G de Triple-GAN, réécrits en PyTorch pour le Space.

Les réseaux ont été appris en Keras (voir le notebook). Le Space gratuit de Hugging Face tourne sur
ZeroGPU, qui n'accepte que PyTorch : preparer_space.py recopie donc les poids Keras dans ces réseaux
identiques, puis vérifie qu'ils donnent les mêmes prédictions.

Seule l'inférence est concernée : le bruit gaussien et le dropout de C, actifs seulement pendant
l'apprentissage, n'ont pas besoin d'être réécrits.
"""
import torch
from torch import nn

K, Z = 10, 100


class Classifieur(nn.Module):
    """Image 28 x 28 (N, 1, 28, 28), pixels dans [0, 1] -> 10 scores (logits)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.dense1 = nn.Linear(7 * 7 * 64, 128)
        self.dense2 = nn.Linear(128, K)

    def forward(self, x):
        x = torch.max_pool2d(torch.relu(self.conv1(x)), 2)
        x = torch.max_pool2d(torch.relu(self.conv2(x)), 2)
        # Keras aplatit dans l'ordre (hauteur, largeur, canaux) : on fait de même
        x = x.permute(0, 2, 3, 1).flatten(1)
        return self.dense2(torch.relu(self.dense1(x)))


class Generateur(nn.Module):
    """[z (100 valeurs), chiffre en one-hot (10 valeurs)] -> image 28 x 28 dans [0, 1]."""

    def __init__(self):
        super().__init__()
        self.dense1 = nn.Linear(Z + K, 500)
        self.bn1 = nn.BatchNorm1d(500, eps=1e-3)       # epsilon de Keras
        self.dense2 = nn.Linear(500, 500)
        self.bn2 = nn.BatchNorm1d(500, eps=1e-3)
        self.dense3 = nn.Linear(500, 784)

    def forward(self, zy):
        h = nn.functional.softplus(self.bn1(self.dense1(zy)))
        h = nn.functional.softplus(self.bn2(self.dense2(h)))
        return torch.sigmoid(self.dense3(h)).view(-1, 28, 28)
