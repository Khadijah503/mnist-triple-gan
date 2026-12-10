# Apprentissage des trois baselines sur les trois tirages.
resultats = {}   # méthode -> liste des erreurs de test (%) sur les trois tirages
pertes = {}      # méthode -> perte d'apprentissage par époque (tirage 0)
config = {"MLP": (mlp, 200), "CNN": (cnn, 200), "CNN + augmentation": (lambda: cnn(True), 400)}

for nom, (construire, epochs) in config.items():
    resultats[nom] = []
    for g in GRAINES:
        keras.utils.set_random_seed(g)
        x_l, y_l = tirage_labels(g)
        m = construire()
        h = entrainer_supervise(m, x_l, y_l, epochs)
        if g == 0: pertes[nom] = h.history["loss"]
        resultats[nom].append(erreur_test(m))
    print(f"{nom:20s} erreur test : {np.mean(resultats[nom]):5.2f} % ± {np.std(resultats[nom]):.2f}", resultats[nom])
