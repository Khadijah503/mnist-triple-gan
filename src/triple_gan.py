"""Entraînement de Triple-GAN (Li et al., NIPS 2017) sur MNIST avec 100 labels.

Trois réseaux sont entraînés à tour de rôle à chaque itération :
    1. D apprend à distinguer les vraies paires (image, label) des paires
       produites par C (image réelle + label prédit) et par G (label + image générée) ;
    2. C apprend avec les 100 labels, la perte adversariale, une perte de
       confiance sur les images sans label et, après un certain nombre
       d'époques, la « pseudo discriminative loss » sur les images de G ;
    3. G apprend à produire des images que D accepte avec leur label.

Utilisation (depuis la racine du projet) :
    python src/triple_gan.py --rapide   (test express pour vérifier que tout tourne)
    python src/triple_gan.py --graine 1 --dossier-sortie resultats/triple_gan/graine_1
"""

import argparse
import os
import time
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn.functional as F

from donnees import preparer_donnees
from modeles import Classifieur, Discriminateur, Generateur
from outils import (accord_generateur_classifieur, choisir_appareil, evaluer_precision, fixer_graine,
                    grille_images_generees,
                    sauvegarder_json, tracer_courbes)


# Les pertes de chaque joueur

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


# Boucle d'entraînement

def tirer_labels_generateur(taille_batch, appareil):
    """Labels équilibrés pour G : p(y) est supposée uniforme (comme dans l'article)."""
    return torch.arange(10, device=appareil).repeat(taille_batch // 10 + 1)[:taille_batch]


def entrainer_triple_gan(donnees, args, appareil):
    classifieur = Classifieur().to(appareil)
    generateur = Generateur(args.dim_bruit).to(appareil)
    discriminateur = Discriminateur(bruit_entree=args.bruit_d_entree, bruit_cache=args.bruit_d_cache).to(appareil)

    optim_c = torch.optim.Adam(classifieur.parameters(), lr=args.lr_c)
    optim_g = torch.optim.Adam(generateur.parameters(), lr=args.lr_gan, betas=(0.5, 0.999))
    optim_d = torch.optim.Adam(discriminateur.parameters(), lr=args.lr_gan, betas=(0.5, 0.999))

    x_etiquete = donnees.x_etiquete.to(appareil)
    y_etiquete = donnees.y_etiquete.to(appareil)
    x_non_etiquete = donnees.x_non_etiquete  # reste sur CPU, on envoie batch par batch
    nb_non_etiquete = len(x_non_etiquete)
    taille_batch = args.taille_batch

    historique = {"epoque": [], "precision_test": [], "accord_C_G": [], "perte_D": [], "perte_G": [],
                  "perte_C_supervisee": [], "duree_s": []}
    ordre = torch.randperm(nb_non_etiquete)
    position = 0

    for epoque in range(1, args.epoques + 1):
        debut_epoque = time.time()
        perte_pseudo_active = epoque > args.debut_perte_pseudo

        # Taux d'apprentissage : constant pendant la première moitié, puis il
        # baisse linéairement jusqu'à la fin. Le modèle se stabilise, ce qui
        # compte puisqu'on garde celui de la dernière époque.
        facteur = coefficient_taux_apprentissage(epoque, args.epoques)
        for optimiseur, taux in ((optim_c, args.lr_c), (optim_g, args.lr_gan), (optim_d, args.lr_gan)):
            for groupe in optimiseur.param_groups:
                groupe["lr"] = taux * facteur
        cumul = {"D": 0.0, "G": 0.0, "C_sup": 0.0}

        for _ in range(args.iterations_par_epoque):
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

            cumul["D"] += perte_d.item()
            cumul["G"] += perte_g.item()
            cumul["C_sup"] += perte_supervisee.item()

        # Fin d'époque : évaluation et suivi
        precision = evaluer_precision(classifieur, donnees.x_test, donnees.y_test, appareil)
        accord = accord_generateur_classifieur(generateur, classifieur, appareil)
        duree = time.time() - debut_epoque
        nb_it = args.iterations_par_epoque
        historique["epoque"].append(epoque)
        historique["precision_test"].append(precision)
        historique["accord_C_G"].append(accord)
        historique["perte_D"].append(cumul["D"] / nb_it)
        historique["perte_G"].append(cumul["G"] / nb_it)
        historique["perte_C_supervisee"].append(cumul["C_sup"] / nb_it)
        historique["duree_s"].append(duree)
        print(f"époque {epoque:3d}/{args.epoques} | précision test {precision:6.2f} % | G reconnu {accord:5.1f} % | "
              f"D {cumul['D'] / nb_it:.3f} | G {cumul['G'] / nb_it:.3f} | "
              f"C sup {cumul['C_sup'] / nb_it:.3f} | R_P {'oui' if perte_pseudo_active else 'non'} | "
              f"{duree:.0f} s", flush=True)

        if epoque % args.frequence_images == 0 or epoque == args.epoques:
            grille_images_generees(generateur, os.path.join(args.dossier_sortie, f"images_epoque_{epoque:03d}.png"),
                                   appareil)

    return classifieur, generateur, discriminateur, historique


@dataclass
class ParametresTripleGAN:
    """Tous les réglages d'une expérience, avec leurs valeurs par défaut."""

    graine: int = 0
    nb_labels: int = 100
    epoques: int = 30
    iterations_par_epoque: int = 200
    taille_batch: int = 100
    dim_bruit: int = 100
    lr_c: float = 1e-3                   # taux d'apprentissage de C
    lr_gan: float = 3e-4                 # taux d'apprentissage de G et D
    alpha: float = 0.5                   # poids des paires de C contre celles de G dans la perte de D
    alpha_pseudo: float = 0.1            # poids de R_P
    debut_perte_pseudo: int = 10         # R_P activée après cette époque (G doit d'abord dessiner de vrais chiffres)
    poids_confiance: float = 0.3         # poids de la perte de confiance
    poids_equilibre: float = 1.0         # poids du terme d'équilibre des classes dans cette perte
    part_pseudo_positifs: float = 0.5    # part des paires « vraies » de D venant de C
    poids_paires_incoherentes: float = 1.0  # poids des paires (vraie image, mauvais chiffre) rejetées par D
    bruit_d_entree: float = 0.3          # bruit gaussien sur l'image à l'entrée de D
    bruit_d_cache: float = 0.2           # bruit gaussien après chaque couche cachée de D
    frequence_images: int = 10           # on enregistre une grille d'images toutes les N époques
    dossier_sortie: str = "resultats/triple_gan/graine_0"


def coefficient_taux_apprentissage(epoque: int, nb_epoques: int) -> float:
    """1 pendant la première moitié, puis décroissance linéaire jusqu'à 1/(moitié)."""
    moitie = nb_epoques // 2
    if epoque <= moitie:
        return 1.0
    return (nb_epoques - epoque + 1) / (nb_epoques - moitie)


def lancer_triple_gan(params: ParametresTripleGAN, donnees=None) -> dict:
    """Lance une expérience complète et enregistre modèles, figures et résultats.

    Renvoie le dictionnaire des résultats (aussi enregistré en JSON).
    """
    appareil = choisir_appareil()
    print(f"Appareil utilisé : {appareil} | graine {params.graine} | sortie {params.dossier_sortie}")
    fixer_graine(params.graine)
    if donnees is None:
        donnees = preparer_donnees(params.nb_labels, params.graine)

    debut = time.time()
    classifieur, generateur, discriminateur, historique = entrainer_triple_gan(donnees, params, appareil)
    duree_totale = time.time() - debut

    # On garde le modèle de la DERNIÈRE époque : choisir la meilleure époque
    # en regardant le test reviendrait à tricher.
    precision_finale = historique["precision_test"][-1]
    print(f"Précision de test finale : {precision_finale:.2f} % (erreur {100 - precision_finale:.2f} %), "
          f"durée {duree_totale / 60:.0f} min")

    os.makedirs(params.dossier_sortie, exist_ok=True)
    torch.save({"classifieur": classifieur.state_dict(), "generateur": generateur.state_dict(),
                "discriminateur": discriminateur.state_dict()},
               os.path.join(params.dossier_sortie, "modeles.pt"))
    tracer_courbes(historique, os.path.join(params.dossier_sortie, "courbes.png"), params.debut_perte_pseudo)
    resultats = {
        "methode": "Triple-GAN",
        "parametres": asdict(params),
        "appareil": str(appareil),
        "duree_totale_min": duree_totale / 60,
        "precision_test_finale": precision_finale,
        "erreur_test_finale": 100 - precision_finale,
        "historique": historique,
    }
    sauvegarder_json(resultats, os.path.join(params.dossier_sortie, "resultats.json"))
    return resultats


def lire_arguments() -> ParametresTripleGAN:
    """Chaque champ de ParametresTripleGAN devient une option, ex. --debut-perte-pseudo 10."""
    parser = argparse.ArgumentParser(description="Triple-GAN sur MNIST avec peu de labels.")
    for champ in fields(ParametresTripleGAN):
        parser.add_argument("--" + champ.name.replace("_", "-"), type=type(champ.default), default=champ.default)
    parser.add_argument("--rapide", action="store_true",
                        help="Version très courte pour vérifier que le code tourne de bout en bout.")
    args = vars(parser.parse_args())
    rapide = args.pop("rapide")
    params = ParametresTripleGAN(**args)
    if rapide:
        params.epoques, params.iterations_par_epoque = 3, 20
        params.debut_perte_pseudo, params.frequence_images = 1, 1
        params.dossier_sortie = "resultats/test_rapide"
    return params


if __name__ == "__main__":
    lancer_triple_gan(lire_arguments())
