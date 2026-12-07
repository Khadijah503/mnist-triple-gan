# Triple-GAN : pertes et étape d'apprentissage, mise à jour de D.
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
