# Configuration : local (CPU) ou Colab (GPU, poids sur Google Drive).
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

EN_COLAB = "google.colab" in sys.modules
SAUVER_SUR_DRIVE = True        # Colab : garder les poids d'une session à l'autre
FORCER_ENTRAINEMENT = False    # True : réapprendre même si les poids existent

gpus = tf.config.list_physical_devices("GPU")
if gpus:                                            # GPU (Colab) : mémoire allouée au besoin
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    APPAREIL = f"GPU : {gpus[0].name}"
else:                                               # CPU (local) : tous les cœurs
    tf.config.threading.set_intra_op_parallelism_threads(os.cpu_count())
    tf.config.threading.set_inter_op_parallelism_threads(2)
    APPAREIL = f"CPU : {os.cpu_count()} cœurs"

if EN_COLAB and SAUVER_SUR_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RES = "/content/drive/MyDrive/MNIST100_TripleGAN/resultats"
else:
    RES = "resultats"                               # poids et historiques sauvegardés
os.makedirs(RES, exist_ok=True)

import keras
from keras import layers
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE

print("Colab" if EN_COLAB else "Local", "|", APPAREIL, "| TensorFlow", tf.__version__, "| Keras", keras.__version__)
print("dossier des résultats :", RES)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
