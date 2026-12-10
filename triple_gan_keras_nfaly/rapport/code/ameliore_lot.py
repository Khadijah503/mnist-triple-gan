# Extrait de src/triple_gan.py : préparation d'un lot.
# 1. On prépare les batches
if position + 2 * taille_batch > nb_non_etiquete:  # nouvelle passe sur les données
    ordre, position = torch.randperm(nb_non_etiquete), 0
# Deux batches distincts d'images sans label :
#  1) x_u sert aux paires (x, label prédit) que D doit rejeter ;
#  2) x_u_positif sert à l'astuce de l'article (section 4) : quelques
#    paires (x, label prédit) sont données à D comme « vraies » pour
#    qu'il n'apprenne pas par cœur les 100 exemples étiquetés.
x_u = x_non_etiquete[ordre[position:position + taille_batch]].to(appareil)
x_u_positif = x_non_etiquete[ordre[position + taille_batch:position + 2 * taille_batch]].to(appareil)
position += 2 * taille_batch

indices_lab = torch.randint(0, len(x_etiquete), (taille_batch,), device=appareil)
x_l, y_l = x_etiquete[indices_lab], y_etiquete[indices_lab]

y_g = tirer_labels_generateur(taille_batch, appareil)
z = torch.randn(taille_batch, args.dim_bruit, device=appareil)
x_g = generateur(z, y_g)

# Les labels des paires « vraies » pseudo-étiquetées : simple prédiction,
# sans gradient (C n'apprend rien de ce passage, ce qui fait gagner du temps).
with torch.no_grad():
    classifieur.eval()
    y_u_positif = classifieur(x_u_positif).argmax(dim=1)
    classifieur.train()

# Un seul passage de C sur les images dont il apprend, pour que la
# batch normalization voie le même mélange d'images à chaque itération.
entrees_c = [x_l, x_u]
if perte_pseudo_active:
    entrees_c.append(x_g.detach())
logits = classifieur(torch.cat(entrees_c))
logits_l = logits[:taille_batch]
logits_u = logits[taille_batch:2 * taille_batch]
y_u = logits_u.argmax(dim=1).detach()
