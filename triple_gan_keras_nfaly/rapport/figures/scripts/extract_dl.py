"""Extrait figures, tableau, valeurs et code du notebook exécuté du projet MNIST 100 labels.

Aucun nombre du rapport n'est recopié à la main : ils viennent de resultats/*.json et du notebook.
Usage (depuis rapport/) : python figures/scripts/extract_dl.py
"""
import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]                     # rapport/
PROJ = ROOT.parent
NB = PROJ / "MNIST100_TripleGAN_EL_YAOUTI_AYA_DIOME_KHADIDIATOU_SYLLA_NFALY.ipynb"
RES = PROJ / "resultats"
GEN = ROOT / "figures" / "generated"
CODE = ROOT / "code"
GEN.mkdir(parents=True, exist_ok=True)
CODE.mkdir(exist_ok=True)
cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]


def src(c):
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def cell(marker):
    hits = [c for c in cells if c["cell_type"] == "code" and marker in src(c)]
    assert len(hits) == 1, (marker, len(hits))
    return hits[0]


def images(marker):
    return [base64.b64decode(o["data"]["image/png"]) for o in cell(marker)["outputs"]
            if "image/png" in o.get("data", {})]


def texte(marker):
    return "".join("".join(o["text"]) for o in cell(marker)["outputs"] if o.get("output_type") == "stream")


def fr(x, nd=2):
    return f"{float(x):.{nd}f}".replace(".", "{,}")


# ------------------------------------------------------------------ figures
figs = {
    "dl-labels.png": ("Les 100 exemples étiquetés", 0),
    "dl-reconstruction.png": ("reconstructions de l'auto-encodeur", 0),
    "dl-courbes.png": ("Erreur de test de C au fil", 0),
    "dl-generation.png": ("Images générées : ligne = label y", 0),
    "dl-interpolation.png": ("Interpolation linéaire de z", 0),
    "dl-bilan.png": ("erreur de test par méthode", 0),
    "dl-confusion.png": ("Matrice de confusion de Triple-GAN", 0),
    "dl-moyennes.png": ("Image moyenne par chiffre", 0),
    "dl-augmentation.png": ("Augmentation : image originale", 0),
    "dl-pertes.png": ("Perte d'apprentissage des baselines", 0),
    "dl-tsne.png": ("t-SNE de 2 000 images de test", 0),
    "dl-renforce.png": ("Images de G reconnues par C (%)", 0),
    "dl-generation-renforce.png": ("Version renforcée : ligne = label y", 0),
    "dl-bilan-general.png": ("toutes les méthodes du groupe", 0),
}
for name, (marker, k) in figs.items():
    (GEN / name).write_bytes(images(marker)[k])

# ------------------------------------------------------------------ tableau et valeurs
res = json.loads((RES / "resultats.json").read_text(encoding="utf-8"))
rows = []
for nom, v in res.items():
    ligne = [nom.replace("+", r"$+$"), fr(np.mean(v)), fr(np.std(v))] + [fr(e) for e in v]
    if nom == "Triple-GAN":
        ligne = [rf"\textbf{{{x}}}" for x in ligne]
    rows.append(" & ".join(ligne) + r" \\")
(GEN / "tab-resultats.tex").write_text(
    "\\begin{tabular}{lrrrrr}\n\\toprule\n"
    "Méthode & Moyenne & Écart-type & Tirage 0 & Tirage 1 & Tirage 2 \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")

hist = {g: json.loads((RES / f"tg_hist_{g}.json").read_text()) for g in range(3)}
m = {k: np.mean(v) for k, v in res.items()}
best = min((k for k in res if k != "Triple-GAN"), key=lambda k: m[k])
accord = texte("accord entre le label demandé").split(":")[-1].strip().rstrip("%").strip()
vals = {
    "valMLP": fr(m["MLP"]), "valCNN": fr(m["CNN"]), "valCNNaug": fr(m["CNN + augmentation"]),
    "valAElin": fr(m["AE gelé + linéaire"]), "valAEft": fr(m["AE + fine-tuning"]),
    "valTG": fr(m["Triple-GAN"]), "valTGsd": fr(np.std(res["Triple-GAN"])),
    "valTGmin": fr(min(res["Triple-GAN"])), "valTGmax": fr(max(res["Triple-GAN"])),
    "valTGepUn": fr(np.mean([h["erreur_test"][0] for h in hist.values()])),
    "valTGepDix": fr(np.mean([h["erreur_test"][9] for h in hist.values()])),
    "valEpochs": str(len(hist[0]["erreur_test"])),
    "valDuree": fr(np.mean([np.mean(h["duree_s"]) for h in hist.values()]) / 60, 1),
    "valAccord": accord,
    "valGain": fr(m[best] - m["Triple-GAN"]),
    "valBestBase": best.replace("+", r"$+$"),
}
# version renforcée (implémentation PyTorch du groupe) : valeurs enregistrées et vérifiées dans le notebook
ren = json.loads((RES / "version_renforcee" / "experiences.json").read_text(encoding="utf-8"))
err = [r["erreur_test_finale"] for r in ren["triple_gan"]]
base = [100 - p for p in ren["baseline"]["precision_test_par_graine"]]
diag = ren["diagnostic"]
pics = [100 - r["historique"]["precision_test"][10] for r in ren["triple_gan"]]      # époque 11 : R_P activée
juges = texte("images de G reconnues (1 000 images)").split("images de G reconnues (1 000 images)")[1]
vals |= {
    "valTGplateau": fr(np.mean([h["erreur_test"][32] for h in hist.values()])),
    "valR": fr(np.mean(err)), "valRsd": fr(np.std(err)), "valRmin": fr(min(err)), "valRmax": fr(max(err)),
    "valRzero": fr(err[0]), "valRbase": fr(np.mean(base)), "valRbasesd": fr(np.std(base)),
    "valRsansRP": fr(ren["sans_RP"]["erreur_test_finale"]),
    "valRpicmin": fr(min(pics), 1), "valRpicmax": fr(max(pics), 1),
    "valDiagGinit": fr(diag["initial"]["historique"]["accord_C_G"][-1], 1),
    "valDiagGpaires": fr(diag["avec_paires_incoherentes"]["historique"]["accord_C_G"][-1], 1),
    "valDiagEinit": fr(diag["initial"]["erreur_test_finale"]),
    "valDiagEpaires": fr(diag["avec_paires_incoherentes"]["erreur_test_finale"]),
    "valJugeMeme": fr(juges.split("même version :")[1].split("%")[0], 1),
    "valJugeAutre": fr(juges.split("section 4 :")[1].split("%")[0], 1),
}
(GEN / "tab-renforce.tex").write_text(
    "\\begin{tabular}{lrrr}\n\\toprule\nMéthode & Graines & Erreur (\\%) & Écart-type \\\\\n\\midrule\n"
    f"Même réseau, 100 labels seuls & {len(base)} & {vals['valRbase']} & {vals['valRbasesd']} \\\\\n"
    f"\\textbf{{Triple-GAN renforcé}} & {len(err)} & \\textbf{{{vals['valR']}}} & {vals['valRsd']} \\\\\n"
    f"Triple-GAN renforcé sans $\\mathcal{{R}}_{{\\mathcal{{P}}}}$ & 1 & {vals['valRsansRP']} & -- \\\\\n"
    "\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
(GEN / "val-dl.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in vals.items()),
                                encoding="utf-8")

# ------------------------------------------------------------------ code commenté (annexe)
def bloc(marker, stop=None):
    s = src(cell(marker))
    return (s.split(stop)[0] if stop else s).strip()


(CODE / "baselines.py").write_text(
    "# Données, tirage des 100 labels et baselines supervisées (extrait du notebook exécuté).\n"
    + bloc("(x_train, y_train), (x_test, y_test)") + "\n\n"
    + bloc("def mlp():", "cnn().summary()") + "\n",
    encoding="utf-8")
(CODE / "autoencodeur.py").write_text(
    "# Pré-apprentissage non supervisé par auto-encodeur (extrait du notebook exécuté).\n"
    + bloc("def encodeur(code=32):") + "\n\n" + bloc('resultats["AE gelé + linéaire"], resultats') + "\n",
    encoding="utf-8")
(CODE / "triple_gan.py").write_text(
    "# Triple-GAN : architectures, étape d'apprentissage et boucle (extrait du notebook exécuté).\n"
    + bloc("Z = 100", "discriminateur().summary") + "\n\n" + bloc("bce = keras.losses") + "\n\n"
    + bloc("def entrainer_triple_gan", "for g in GRAINES:") + "\n", encoding="utf-8")

(CODE / "version_renforcee.py").write_text(
    "# Version renforcée : classifieur et générateur (poids recopiés de l'implémentation PyTorch du groupe).\n"
    + bloc("def classifieur_renforce():", "REN = f") + "\n\n"
    "# Dans la perte de D (PyTorch) : paires incohérentes, vraie image et mauvais label, à rejeter.\n"
    "# y_incoherent = (y_reel + torch.randint(1, 10, y_reel.shape)) % 10\n"
    "# d_incoherent = discriminateur(x_reel, y_incoherent)\n"
    "# perte_d = perte_d + F.binary_cross_entropy_with_logits(d_incoherent, torch.zeros_like(d_incoherent))\n",
    encoding="utf-8")
(CODE / "baselines_entrainement.py").write_text(
    "# Apprentissage des trois baselines sur les trois tirages.\n"
    + bloc("pertes = {}") + "\n", encoding="utf-8")
(CODE / "config.py").write_text(
    "# Configuration : local (CPU) ou Colab (GPU, poids sur Google Drive).\n"
    + bloc("EN_COLAB = ") + "\n", encoding="utf-8")

# Annexe du rapport : trois extraits, car une boîte de code ne se coupe pas entre deux pages.
(CODE / "tg_reseaux.py").write_text(
    "# Triple-GAN : hyper-paramètres et architectures de C, G et D.\n"
    + bloc("Z = 100", "discriminateur().summary") + "\n", encoding="utf-8")
etape = bloc("bce = keras.losses")
coupe = etape.index("        # 2. C")
(CODE / "tg_etape_d.py").write_text(
    "# Triple-GAN : pertes et étape d'apprentissage, mise à jour de D.\n"
    + etape[:coupe].rstrip() + "\n", encoding="utf-8")
(CODE / "tg_etape_cg.py").write_text(
    "# Suite de etape() : mises à jour de C puis de G.\n"
    + etape[coupe:] + "\n", encoding="utf-8")
(CODE / "tg_boucle.py").write_text(
    "# Triple-GAN : boucle d'apprentissage sur un tirage des 100 labels.\n"
    + bloc("def entrainer_triple_gan", "for g in GRAINES:") + "\n", encoding="utf-8")

print("figures :", len(figs), "| valeurs :", vals)
