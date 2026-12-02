"""Étape 4 — Entraînement et évaluation (découpage ALÉATOIRE du projet) de classifieurs d'émotions.

Sélection des hyperparamètres sur validation; test utilisé une seule fois.
ATTENTION : ce découpage laisse les mêmes phrases de base dans train et test (fuite),
d'où des scores de 100 %. Ce script sert de DIAGNOSTIC DE FUITE et produit le modèle
sauvegardé. L'évaluation de référence est src/evaluation_stricte.py.

Entrée  : data/{train,validation,test}.csv
Sorties : models/modele_final.joblib, reports/metrics/{split_aleatoire_fuite.json,comparaison_validation.csv},
          reports/errors/erreurs_split_aleatoire.csv, reports/figures/modele/*.png
Lancement : python "projet ML/src/entrainement.py"
"""
import json, re, time, joblib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

from config import (DATA_DIR as D, ERRORS_DIR, FIG_MODEL_DIR as PL, METRICS_DIR,
                    MODEL_FILE, ensure_dirs)
ensure_dirs()
tr, va, te = (pd.read_csv(D / f"{n}.csv") for n in ("train", "validation", "test"))
LABELS = sorted(tr.emotion.unique())

NOISE = re.compile(r"[^\w\s]|_", re.U)
def core(t):  # texte sans emojis/ponctuation, pour détecter les recouvrements
    return re.sub(r"\s+", " ", NOISE.sub(" ", t)).strip()
for d in (tr, va, te): d["core"] = d.text.map(core)

# ---- 1. Diagnostic de fuite entre partitions
train_cores = set(tr.core)
for d in (va, te): d["seen"] = d.core.isin(train_cores)
leak = {"val_core_deja_vu": float(va.seen.mean()), "test_core_deja_vu": float(te.seen.mean())}
# cohérence des étiquettes pour un même texte "core"
g = pd.concat([tr, va, te]).groupby("core").emotion.nunique()
leak["coeurs_multi_etiquettes"] = int((g > 1).sum()); leak["coeurs_distincts"] = int(len(g))
print(leak)

# ---- 2. Modèles
def feats(fit_df, dfs, char=True):
    w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    mats = [w.fit_transform(fit_df.core)]; vs = [w]
    if char:
        c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300000)
        mats = [hstack([mats[0], c.fit_transform(fit_df.core)]).tocsr()]; vs.append(c)
    outs = [mats[0]]
    for d in dfs:
        m = [vs[0].transform(d.core)] + ([vs[1].transform(d.core)] if char else [])
        outs.append(hstack(m).tocsr() if char else m[0])
    return vs, outs

vs, (Xtr, Xva, Xte) = feats(tr, [va, te])
cands = {"Majoritaire (baseline)": DummyClassifier(strategy="most_frequent")}
for C in (0.3, 1, 3, 10):
    cands[f"LogReg C={C}"] = LogisticRegression(C=C, max_iter=2000)
    cands[f"LinearSVC C={C}"] = LinearSVC(C=C / 3)
for a in (0.1, 0.3, 1.0):
    cands[f"ComplementNB a={a}"] = ComplementNB(alpha=a)

rows, fitted = [], {}
for name, m in cands.items():
    t = time.time(); m.fit(Xtr, tr.emotion); p = m.predict(Xva); fitted[name] = m
    rows.append({"modele": name, "acc_val": accuracy_score(va.emotion, p),
                 "f1_macro_val": f1_score(va.emotion, p, average="macro"), "sec": round(time.time() - t, 1)})
    print(rows[-1])
sel = pd.DataFrame(rows).sort_values("f1_macro_val", ascending=False)
sel.to_csv(METRICS_DIR / "comparaison_validation.csv", index=False)
best = sel.iloc[0].modele; print("Meilleur sur validation:", best)

# ---- 3. Évaluation finale sur test (modèle réentraîné sur train+validation)
trva = pd.concat([tr, va], ignore_index=True)
vs2, (Xa, Xt) = feats(trva, [te])
final = cands[best].__class__(**cands[best].get_params()).fit(Xa, trva.emotion)
pred = final.predict(Xt); y = te.emotion
res = {"modele": best, "leakage": leak,
       "test": {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro")}}
seen = te.seen.values
trcores2 = set(trva.core); seen2 = te.core.isin(trcores2).values
for k, msk in (("texte_deja_vu_en_train+val", seen2), ("texte_inedit", ~seen2)):
    res[k] = {"n": int(msk.sum()), "accuracy": accuracy_score(y[msk], pred[msk]),
              "f1_macro": f1_score(y[msk], pred[msk], average="macro")}
res["par_theme"] = {t: {"n": int((te.topic == t).sum()), "f1_macro": f1_score(y[te.topic == t], pred[te.topic == t], average="macro")}
                    for t in sorted(te.topic.unique())}
res["rapport"] = classification_report(y, pred, output_dict=True, digits=4)
# baseline "mémorisation" : prédire l'étiquette majoritaire du texte déjà vu
res["baseline_majoritaire_test"] = float(DummyClassifier(strategy="most_frequent").fit(Xa, trva.emotion).score(Xt, y))
print(classification_report(y, pred, digits=4)); print({k: res[k] for k in ("test", "texte_deja_vu_en_train+val", "texte_inedit")})

# Sensibilité à l'inédit : on réentraîne sur train seul et on évalue sur test inédit
mtr = cands[best].__class__(**cands[best].get_params()).fit(Xtr, tr.emotion)
pt = mtr.predict(Xte); u = ~te.seen.values
res["train_seul_texte_inedit"] = {"n": int(u.sum()), "accuracy": accuracy_score(y[u], pt[u]), "f1_macro": f1_score(y[u], pt[u], average="macro")}

# ---- 4. Robustesse : split par "core" (aucun texte commun) avec validation croisée groupée
from sklearn.model_selection import GroupKFold
allx = pd.concat([tr, va, te], ignore_index=True)
gk = GroupKFold(n_splits=5); f1s = []
for a, b in gk.split(allx, allx.emotion, groups=allx.core):
    _, (xa, xb) = feats(allx.iloc[a], [allx.iloc[b]])
    mm = cands[best].__class__(**cands[best].get_params()).fit(xa, allx.emotion.iloc[a])
    f1s.append(f1_score(allx.emotion.iloc[b], mm.predict(xb), average="macro"))
res["cv_groupee_f1_macro"] = {"folds": f1s, "moyenne": float(np.mean(f1s)), "ecart_type": float(np.std(f1s))}
print(res["cv_groupee_f1_macro"])

# ---- 5. Graphiques et sauvegarde
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay(confusion_matrix(y, pred, labels=LABELS), display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Matrice de confusion (test)\n{best}"); plt.tight_layout(); plt.savefig(PL / "matrice_confusion.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(sel.modele[::-1], sel.f1_macro_val[::-1], color="#3b6ea5"); ax.set_xlabel("F1 macro (validation)")
ax.set_xlim(0, 1); plt.tight_layout(); plt.savefig(PL / "comparaison_modeles.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(5, 3.5))
v = [res["texte_deja_vu_en_train+val"]["f1_macro"], res["texte_inedit"]["f1_macro"], res["cv_groupee_f1_macro"]["moyenne"]]
ax.bar(["Texte déjà vu", "Texte inédit", "CV groupée"], v, color=["#9aa", "#c0504d", "#4f81bd"]); ax.set_ylim(0, 1)
ax.set_ylabel("F1 macro"); ax.set_title("Effet du recouvrement de textes"); plt.tight_layout(); plt.savefig(PL / "effet_recouvrement.png", dpi=150); plt.close()

# erreurs
err = te.assign(pred=pred)[pred != y.values][["text", "topic", "emotion", "pred"]]
err.head(200).to_csv(ERRORS_DIR / "erreurs_split_aleatoire.csv", index=False, encoding="utf-8-sig")
joblib.dump({"vectorizers": vs2, "model": final, "labels": LABELS}, MODEL_FILE)
with open(METRICS_DIR / "split_aleatoire_fuite.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2, ensure_ascii=False, default=float)
