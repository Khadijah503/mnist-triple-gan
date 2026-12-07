# Triple-GAN : architectures, étape d'apprentissage et boucle (extrait du notebook exécuté).
Z = 100                        # dimension du bruit z
ALPHA, ALPHA_P, W_U = 0.5, 0.1, 0.3
EPOCHS_TG = 40
SEUIL_RP = 10   # époque à partir de laquelle R_P est activée
BATCH = 100

def classifieur():
    # même architecture que le CNN de référence (section 2), avec du bruit en entrée et des logits en sortie
    return keras.Sequential([
        keras.Input((28, 28, 1)), layers.GaussianNoise(0.15),
        layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"), layers.Dropout(0.5),
        layers.Dense(K)], name="C")

def generateur():
    return keras.Sequential([
        keras.Input((Z + K,)),                                     # [z, y one-hot]
        layers.Dense(500), layers.BatchNormalization(), layers.Activation("softplus"),
        layers.Dense(500), layers.BatchNormalization(), layers.Activation("softplus"),
        layers.Dense(784, activation="sigmoid"), layers.Reshape((28, 28, 1))], name="G")

def discriminateur():
    x, y = keras.Input((28, 28, 1)), keras.Input((K,))
    h = layers.Concatenate()([layers.Flatten()(x), y])
    for n, bruit in [(1000, 0.3), (500, 0.5), (250, 0.5)]:
        h = layers.GaussianNoise(bruit)(h)
        h = layers.LeakyReLU(0.2)(layers.Dense(n)(h))
        h = layers.Concatenate()([h, y])                           # le label à chaque couche
    return keras.Model([x, y], layers.Dense(1)(h), name="D")      # logit de « paire réelle »

bce = keras.losses.BinaryCrossentropy(from_logits=True)
ce = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

def creer_triple_gan():
    C, G, D = classifieur(), generateur(), discriminateur()
    opt = {n: keras.optimizers.Adam(3e-4, beta_1=0.5) for n in "CGD"}

    @tf.function
    def etape(x_lab, y_lab, x_u, x_u2, activer_rp):
        n = tf.shape(x_u)[0]
        y_g = tf.random.uniform([n], 0, K, dtype=tf.int32)      # labels tirés selon p(y) uniforme
        y_g1 = tf.one_hot(y_g, K)
        z = tf.random.normal([n, Z])
        x_g = G(tf.concat([z, y_g1], 1), training=True)
        y_c = tf.one_hot(tf.argmax(C(x_u, training=False), 1), K)         # pseudo-labels de C
        y_pl = tf.one_hot(tf.argmax(C(x_u2, training=False), 1), K)       # positifs supplémentaires pour D

        # 1. D : vraies paires contre paires de C (poids alpha) et de G (poids 1 - alpha)
        with tf.GradientTape() as t:
            d_vrai = D([tf.concat([x_lab, x_u2], 0), tf.concat([tf.one_hot(y_lab, K), y_pl], 0)], training=True)
            d_c, d_g = D([x_u, y_c], training=True), D([x_g, y_g1], training=True)
            l_D = bce(tf.ones_like(d_vrai), d_vrai) + ALPHA * bce(tf.zeros_like(d_c), d_c) \
                  + (1 - ALPHA) * bce(tf.zeros_like(d_g), d_g)
        opt["D"].apply_gradients(zip(t.gradient(l_D, D.trainable_weights), D.trainable_weights))

        # 2. C : terme adverse (REINFORCE) + R_L + R_U + alpha_P R_P
        with tf.GradientTape() as t:
            logits_u = C(x_u, training=True)
            p_u = tf.nn.softmax(logits_u)
            y_hat = tf.argmax(logits_u, 1)
            log_pc = tf.reduce_sum(tf.one_hot(y_hat, K) * tf.nn.log_softmax(logits_u), 1)
            log_1_moins_D = tf.stop_gradient(-tf.nn.softplus(D([x_u, tf.one_hot(y_hat, K)], training=False))[:, 0])
            l_adv = ALPHA * tf.reduce_mean(log_1_moins_D * log_pc)
            r_l = ce(y_lab, C(x_lab, training=True))
            entropie = -tf.reduce_mean(tf.reduce_sum(p_u * tf.math.log(p_u + 1e-8), 1))
            equilibre = -tf.reduce_mean(tf.math.log(tf.reduce_mean(p_u, 0) + 1e-8))
            r_p = ce(y_g, C(tf.stop_gradient(x_g), training=True))
            l_C = l_adv + r_l + W_U * (entropie + equilibre) + tf.cast(activer_rp, tf.float32) * ALPHA_P * r_p
        opt["C"].apply_gradients(zip(t.gradient(l_C, C.trainable_weights), C.trainable_weights))

        # 3. G : version non saturante, maximise log D(G(z, y), y)
        with tf.GradientTape() as t:
            d_g = D([G(tf.concat([z, y_g1], 1), training=True), y_g1], training=True)
            l_G = (1 - ALPHA) * bce(tf.ones_like(d_g), d_g)
        opt["G"].apply_gradients(zip(t.gradient(l_G, G.trainable_weights), G.trainable_weights))
        return l_D, l_C, l_G

    return C, G, D, etape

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
