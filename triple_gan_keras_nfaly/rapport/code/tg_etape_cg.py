# Suite de etape() : mises à jour de C puis de G.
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
