# Pré-apprentissage non supervisé par auto-encodeur (extrait du notebook exécuté).
def encodeur(code=32):
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Conv2D(32, 3, strides=2, padding="same", activation="relu"),   # 14x14
        layers.Conv2D(64, 3, strides=2, padding="same", activation="relu"),   # 7x7
        layers.Flatten(), layers.Dense(code)], name="encodeur")

def decodeur(code=32):
    return keras.Sequential([
        keras.Input((code,)), layers.Dense(7 * 7 * 64, activation="relu"), layers.Reshape((7, 7, 64)),
        layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu"),
        layers.Conv2DTranspose(1, 3, strides=2, padding="same", activation="sigmoid")], name="decodeur")

keras.utils.set_random_seed(0)
enc = encodeur()
ae = keras.Sequential([enc, decodeur()], name="autoencodeur")
ae.compile("adam", "binary_crossentropy")
if os.path.exists(f"{RES}/encodeur.weights.h5") and not FORCER_ENTRAINEMENT:
    ae.load_weights(f"{RES}/autoencodeur.weights.h5")
else:
    ae.fit(x_unlab, x_unlab, epochs=10, batch_size=256, verbose=0)   # pas de label
    ae.save_weights(f"{RES}/autoencodeur.weights.h5"); enc.save_weights(f"{RES}/encodeur.weights.h5")
print("erreur de reconstruction (BCE) sur le test :", round(ae.evaluate(x_test, x_test, verbose=0), 4))

resultats["AE gelé + linéaire"], resultats["AE + fine-tuning"] = [], []
for g in GRAINES:
    keras.utils.set_random_seed(g)
    x_l, y_l = tirage_labels(g)
    e = encodeur(); e.load_weights(f"{RES}/encodeur.weights.h5")
    clf = keras.Sequential([keras.Input((28, 28, 1)), e, layers.Dense(K, activation="softmax")])
    e.trainable = False                                         # 1. encodeur gelé
    entrainer_supervise(clf, x_l, y_l, epochs=300, lr=1e-2)
    resultats["AE gelé + linéaire"].append(erreur_test(clf))
    e.trainable = True                                          # 2. fine-tuning de tout le réseau
    entrainer_supervise(clf, x_l, y_l, epochs=100, lr=1e-4)
    resultats["AE + fine-tuning"].append(erreur_test(clf))
for nom in ["AE gelé + linéaire", "AE + fine-tuning"]:
    print(f"{nom:20s} erreur test : {np.mean(resultats[nom]):5.2f} % ± {np.std(resultats[nom]):.2f}", resultats[nom])
