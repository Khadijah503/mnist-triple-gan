# Extrait de src/triple_gan.py : coûts de D et de C.
def perte_discriminateur(d_reel, d_classifieur, d_generateur, alpha):
    """D doit dire « vrai » (1) aux vraies paires et « faux » (0) aux paires de C et G.

    alpha règle le poids relatif des paires de C et de G (1/2 dans l'article).
    """
    vrai = F.binary_cross_entropy_with_logits(d_reel, torch.ones_like(d_reel))
    faux_c = F.binary_cross_entropy_with_logits(d_classifieur, torch.zeros_like(d_classifieur))
    faux_g = F.binary_cross_entropy_with_logits(d_generateur, torch.zeros_like(d_generateur))
    return vrai + alpha * faux_c + (1 - alpha) * faux_g


def perte_adversariale_classifieur(logits_non_etiquete, labels_predits, d_classifieur):
    """Gradient de type REINFORCE pour que C produise des paires que D accepte.

    Le label prédit est discret : on ne peut pas dériver D(x, y) par rapport à C.
    On utilise donc l'astuce REINFORCE : log p_c(y|x) est multiplié par la
    « récompense » log(1 - D(x, y)), traitée comme une constante. Comme dans
    l'article, y est le label le plus probable plutôt qu'un label tiré au hasard.
    """
    log_probas = F.log_softmax(logits_non_etiquete, dim=1)
    log_proba_label = log_probas.gather(1, labels_predits.unsqueeze(1)).squeeze(1)
    recompense = -F.softplus(d_classifieur).detach()  # = log(1 - sigmoid(d)), toujours négatif
    return (log_proba_label * recompense).mean()


def perte_confiance(logits_non_etiquete, poids_equilibre):
    """Perte de confiance de CatGAN sur les images sans label.

    1) l'entropie de p_c(y|x) pousse C à donner des prédictions nettes ;
    2) le second terme pousse la prédiction moyenne du batch vers la loi
       uniforme, pour éviter que C mette tout dans une seule classe.
    """
    probas = F.softmax(logits_non_etiquete, dim=1)
    entropie = -(probas * F.log_softmax(logits_non_etiquete, dim=1)).sum(dim=1).mean()
    proba_moyenne = probas.mean(dim=0)
    equilibre = -torch.log(proba_moyenne + 1e-8).mean()  # entropie croisée avec la loi uniforme
    return entropie + poids_equilibre * equilibre
