# Extrait de src/triple_gan.py : mises à jour de D, C puis G.
# 2. Mise à jour de D
nb_pos = int(args.part_pseudo_positifs * taille_batch)
x_reel = torch.cat([x_l[:taille_batch - nb_pos], x_u_positif[:nb_pos]])
y_reel = torch.cat([y_l[:taille_batch - nb_pos], y_u_positif[:nb_pos]])
perte_d = perte_discriminateur(
    discriminateur(x_reel, y_reel),
    discriminateur(x_u, y_u),
    discriminateur(x_g.detach(), y_g),
    args.alpha,
)
if args.poids_paires_incoherentes > 0:
    # Vraies images associées à un MAUVAIS chiffre : D doit les rejeter.
    # Il est ainsi obligé de vérifier que l'image correspond au chiffre,
    # et G reçoit un signal pour dessiner le chiffre demandé.
    y_incoherent = (y_reel + torch.randint(1, 10, y_reel.shape, device=appareil)) % 10
    d_incoherent = discriminateur(x_reel, y_incoherent)
    perte_d = perte_d + args.poids_paires_incoherentes * F.binary_cross_entropy_with_logits(
        d_incoherent, torch.zeros_like(d_incoherent))
optim_d.zero_grad()
perte_d.backward()
optim_d.step()

# 3. Mise à jour de C
with torch.no_grad():
    d_classifieur = discriminateur(x_u, y_u)
perte_supervisee = F.cross_entropy(logits_l, y_l)  # R_L dans l'article
perte_c = (perte_supervisee
           + args.alpha * perte_adversariale_classifieur(logits_u, y_u, d_classifieur)
           + args.poids_confiance * perte_confiance(logits_u, args.poids_equilibre))
if perte_pseudo_active:
    logits_g = logits[2 * taille_batch:]
    perte_c = perte_c + args.alpha_pseudo * F.cross_entropy(logits_g, y_g)  # R_P
optim_c.zero_grad()
perte_c.backward()
optim_c.step()

# 4. Mise à jour de G
# Forme « non saturante » : on maximise log D(G(z, y), y) plutôt que
# de minimiser log(1 - D), ce qui donne de meilleurs gradients au début.
d_generateur = discriminateur(x_g, y_g)
perte_g = F.binary_cross_entropy_with_logits(d_generateur, torch.ones_like(d_generateur))
optim_g.zero_grad()
perte_g.backward()
optim_g.step()
