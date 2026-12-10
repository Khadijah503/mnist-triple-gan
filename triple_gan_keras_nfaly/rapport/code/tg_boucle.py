# Triple-GAN : boucle d'apprentissage sur un tirage des 100 labels.
def entrainer_triple_gan(graine):
    keras.utils.set_random_seed(graine)
    rng = np.random.default_rng(graine)
    x_l, y_l = tirage_labels(graine)
    C, G, D, etape = creer_triple_gan()
    hist = {"erreur_test": [], "l_D": [], "l_C": [], "l_G": [], "duree_s": []}
    for ep in range(EPOCHS_TG):
        t0 = time.time()
        perm, perm2 = rng.permutation(len(x_unlab)), rng.permutation(len(x_unlab))
        for i in range(0, len(x_unlab) - BATCH + 1, BATCH):
            il = rng.permutation(len(x_l))[:BATCH // 2]          # 50 exemples étiquetés par lot
            l_D, l_C, l_G = etape(x_l[il], y_l[il], x_unlab[perm[i:i + BATCH]],
                                  x_unlab[perm2[i:i + BATCH // 2]], ep >= SEUIL_RP)
        hist["erreur_test"].append(erreur_test(C))
        for k, v in zip(["l_D", "l_C", "l_G"], [l_D, l_C, l_G]): hist[k].append(float(v))
        hist["duree_s"].append(time.time() - t0)
        print(f"graine {graine} | époque {ep + 1:2d} | erreur test {hist['erreur_test'][-1]:5.2f} % | {hist['duree_s'][-1]:.0f} s")
    C.save_weights(f"{RES}/tg_C_{graine}.weights.h5"); G.save_weights(f"{RES}/tg_G_{graine}.weights.h5")
    json.dump(hist, open(f"{RES}/tg_hist_{graine}.json", "w"))
