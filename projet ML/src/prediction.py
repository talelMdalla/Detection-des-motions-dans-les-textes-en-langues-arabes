"""Étape 6 — Prédiction : applique le modèle sauvegardé à un ou plusieurs textes arabes.

Lancement :
    python "projet ML/src/prediction.py" "نص عربي 1" "نص عربي 2"
Sans argument, un exemple est utilisé.
"""
import re
import sys

import joblib
from scipy.sparse import hstack

from config import MODEL_FILE

EXEMPLE = "تفاقم الأزمات الصحية وتأخر التدخل السريع"


def clean(text: str) -> str:
    """Même normalisation que l'entraînement : sans emojis ni ponctuation."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]|_", " ", text)).strip()


def predict(texts: list[str]) -> list[str]:
    bundle = joblib.load(MODEL_FILE)
    vectorizers, model = bundle["vectorizers"], bundle["model"]
    features = hstack([v.transform([clean(t) for t in texts]) for v in vectorizers]).tocsr()
    return list(model.predict(features))


if __name__ == "__main__":
    inputs = sys.argv[1:] or [EXEMPLE]
    for text, label in zip(inputs, predict(inputs)):
        print(f"{label}\t{text}")
