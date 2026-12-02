"""Étape 5 — Évaluation stricte (RÉFÉRENCE) : aucune phrase de base (gabarit) commune entre train et test.
Les ~1 600 phrases de base du corpus sont associées chacune à une seule émotion; la séparation
aléatoire du projet les partage entre partitions. Ici on sépare PAR phrase de base.

Entrée  : data/{train,validation,test}.csv
Sorties : reports/metrics/evaluation_stricte.json, reports/errors/erreurs_evaluation_stricte.csv,
          reports/figures/modele/matrice_confusion_stricte.png
Lancement : python "projet ML/src/evaluation_stricte.py"
"""
import json, re, collections
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

from config import DATA_DIR as D, ERRORS_DIR, FIG_MODEL_DIR as PL, METRICS_DIR, ensure_dirs
ensure_dirs()
df = pd.concat([pd.read_csv(D / f"{n}.csv") for n in ("train", "validation", "test")], ignore_index=True)
N = re.compile(r"[^\w\s]|_", re.U)
df["core"] = df.text.map(lambda t: re.sub(r"\s+", " ", N.sub(" ", t)).strip())
pref = []
for k in (1, 2, 3, 4):
    c = collections.Counter(" ".join(t.split()[:k]) for t in df.core)
    pref += [p for p, n in c.items() if n >= 900]
pref = sorted(set(pref), key=lambda p: -len(p.split()))
def base(t):
    for p in pref:
        if t.startswith(p + " "): return t[len(p) + 1:]
    return t
df["base"] = df.core.map(base)
print("phrases de base distinctes:", df.base.nunique())

def vec(kind):
    if kind == "mots": return [TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)]
    if kind == "car": return [TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)]
    return vec("mots") + vec("car")
def run(model, kind, a, b, text="base"):
    vs = vec(kind); Xa = hstack([v.fit_transform(a[text]) for v in vs]).tocsr()
    Xb = hstack([v.transform(b[text]) for v in vs]).tocsr()
    m = model().fit(Xa, a.emotion); return m.predict(Xb)

# Texte d'entrée = phrase de base (le préfixe aléatoire et l'emoji ne portent pas de signal) 
models = {"LogReg": lambda: LogisticRegression(C=3, max_iter=2000), "LinearSVC": lambda: LinearSVC(C=0.3),
          "ComplementNB": lambda: ComplementNB(alpha=0.3)}
res = {"phrases_base": int(df.base.nunique()), "cv_par_phrase": {}}
gkf = GroupKFold(n_splits=5)
for kind in ("mots", "car", "mots+car"):
    for name, mk in models.items():
        f = []
        for a, b in gkf.split(df, df.emotion, df.base):
            p = run(mk, kind, df.iloc[a], df.iloc[b]); f.append(f1_score(df.emotion.iloc[b], p, average="macro"))
        res["cv_par_phrase"][f"{name} | {kind}"] = {"f1_macro_moy": float(np.mean(f)), "std": float(np.std(f))}
        print(name, kind, round(np.mean(f), 4), round(np.std(f), 4))

# Découpage final 70/15/15 par phrase de base ; sélection sur validation, rapport sur test
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
rest, te = next(gss.split(df, groups=df.base)); rest, te = df.iloc[rest], df.iloc[te]
tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=0.176, random_state=42).split(rest, groups=rest.base))
tr, va = rest.iloc[tr_i], rest.iloc[va_i]
assert not set(tr.base) & set(te.base) and not set(va.base) & set(te.base)
print("tailles", len(tr), len(va), len(te), "| phrases de base:", tr.base.nunique(), va.base.nunique(), te.base.nunique())
sc = {}
for kind in ("mots", "car", "mots+car"):
    for name, mk in models.items():
        sc[(name, kind)] = f1_score(va.emotion, run(mk, kind, tr, va), average="macro")
(bn, bk) = max(sc, key=sc.get); print("meilleur (validation):", bn, bk, sc[(bn, bk)])
trva = pd.concat([tr, va]); p = run(models[bn], bk, trva, te); y = te.emotion
res["split_par_phrase"] = {"modele": f"{bn} | {bk}", "n_train": len(trva), "n_test": len(te),
    "val_scores": {f"{k[0]} | {k[1]}": v for k, v in sc.items()},
    "test_accuracy": accuracy_score(y, p), "test_f1_macro": f1_score(y, p, average="macro"),
    "rapport": classification_report(y, p, output_dict=True),
    "par_theme": {t: f1_score(y[te.topic == t], p[(te.topic == t).values], average="macro") for t in sorted(te.topic.unique())}}
# Baseline mots-clés : texte complet (avec préfixe+emoji) pour vérifier que ceux-ci n'aident pas
p2 = run(models[bn], bk, trva, te, text="text"); res["split_par_phrase"]["test_f1_texte_brut"] = f1_score(y, p2, average="macro")
print(classification_report(y, p, digits=4)); print("brut:", res["split_par_phrase"]["test_f1_texte_brut"])
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay(confusion_matrix(y, p, labels=sorted(y.unique())), display_labels=sorted(y.unique())).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Test disjoint par phrase\n{bn} | {bk}"); plt.tight_layout(); plt.savefig(PL / "matrice_confusion_stricte.png", dpi=150); plt.close()
te.assign(pred=p)[p != y.values][["text", "topic", "emotion", "pred"]].to_csv(ERRORS_DIR / "erreurs_evaluation_stricte.csv", index=False, encoding="utf-8-sig")
with open(METRICS_DIR / "evaluation_stricte.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2, ensure_ascii=False, default=float)
