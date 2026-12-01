import joblib, re
from scipy.sparse import hstack

bundle = joblib.load("modele/modele_final.joblib")
vecs, model = bundle["vectorizers"], bundle["model"]

def clean(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]|_", " ", t)).strip()

texts = ["تفاقم الأزمات الصحية وتأخر التدخل السريع"]
X = hstack([v.transform([clean(t) for t in texts]) for v in vecs]).tocsr()
print(model.predict(X))