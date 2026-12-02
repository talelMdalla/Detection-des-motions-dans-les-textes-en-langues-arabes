# Détection des émotions dans des textes arabes — partie ML

Pipeline de préparation, d'exploration et de classification d'émotions (`joy`, `anger`, `sadness`, `hope`, `neutral`) sur six thèmes (`sport`, `economy`, `politics`, `religion`, `technology`, `health`). Le corpus de référence compte 49 055 textes après nettoyage. La collecte par agent IA se trouve dans [`../AI_agent/`](../AI_agent/).

## Résultat de référence

| Évaluation | F1 macro | Remarque |
|---|---:|---|
| **Test disjoint par phrase de base** (LinearSVC, mots + caractères) | **0,947** | Évaluation de référence, `src/evaluation_stricte.py` |
| Validation croisée par phrase de base (5 plis) | 0,935 ± 0,005 | Même script |
| Découpage aléatoire 70/15/15 | 1,000 | **Surestimé** : fuite entre partitions, voir ci-dessous |

Les thèmes les plus difficiles sont `health` (F1 0,85) et `economy` (0,91).

**Pourquoi 1,000 est trompeur.** Les textes du corpus sont construits autour d'environ 1 591 phrases de base, chacune associée à une seule émotion, auxquelles s'ajoutent un préfixe et un emoji variables. Un découpage aléatoire place les mêmes phrases de base dans train et test : le modèle les reconnaît sans généraliser. `src/entrainement.py` conserve ce découpage comme **diagnostic de fuite** ; seule l'évaluation stricte mesure la généralisation à des phrases nouvelles. Ces scores ne disent pas comment le modèle se comporterait sur de vrais textes issus du Web.

## Structure

```text
projet ML/
├── README.md
├── requirements.txt
├── src/                      # code, un script par étape
│   ├── config.py             #   chemins et constantes partagés
│   ├── preparation.py        #   1. nettoyage, déduplication, découpage 70/15/15
│   ├── exploration.py        #   2. statistiques et rapport exploratoire
│   ├── visualisation.py      #   3. graphiques d'exploration
│   ├── entrainement.py       #   4. modèles, diagnostic de fuite, sauvegarde du modèle
│   ├── evaluation_stricte.py #   5. évaluation de référence (découpage par phrase de base)
│   └── prediction.py         #   6. prédiction avec le modèle sauvegardé
├── data/                     # jeu nettoyé et partitions train / validation / test
├── models/                   # modele_final.joblib
├── reports/                  # sorties générées par les scripts (ne pas éditer à la main)
│   ├── metrics/              #   JSON et CSV de statistiques et de résultats
│   ├── errors/               #   exemples d'erreurs de classification
│   ├── figures/              #   exploration/ et modele/
│   └── rapport_exploratoire.md
└── docs/                     # documentation rédigée à la main
    ├── collecte_et_methodologie.md
    └── dictionnaire_donnees.md
```

## Utilisation

Les scripts calculent leurs chemins à partir de leur propre emplacement : ils se lancent depuis n'importe quel dossier. Exemples depuis la racine du dépôt :

```bash
pip install -r "projet ML/requirements.txt"

python "projet ML/src/preparation.py"          # -> data/, reports/metrics/statistiques.json
python "projet ML/src/exploration.py"          # -> reports/metrics/, reports/rapport_exploratoire.md
python "projet ML/src/visualisation.py"        # -> reports/figures/exploration/
python "projet ML/src/entrainement.py"         # -> models/, reports/ (quelques minutes)
python "projet ML/src/evaluation_stricte.py"   # -> reports/metrics/evaluation_stricte.json (quelques minutes)

python "projet ML/src/prediction.py" "نص عربي"  # -> émotion prédite
```

`preparation.py` lit `AI_agent/output/dataset.csv` s'il existe, sinon le corpus de référence `AI_agent/output/arabic_topic_emotion_dataset_50000.csv`. La graine est fixée (42) : relancer les scripts redonne les mêmes partitions.

## Formats

CSV en UTF-8 avec BOM, schéma `id,text,topic,emotion`. Pour un classifieur, utiliser `text` comme entrée et `emotion` comme cible ; exclure `id`. Détails dans [`docs/dictionnaire_donnees.md`](docs/dictionnaire_donnees.md) et démarche dans [`docs/collecte_et_methodologie.md`](docs/collecte_et_methodologie.md).

## Limites connues

- Le modèle sauvegardé (`models/modele_final.joblib`) provient du pipeline à découpage aléatoire, pas du découpage par phrase de base.
- Les annotations ont été produites avec l'aide d'un LLM et n'ont pas été validées par des humains ; la provenance ligne par ligne du corpus de référence n'est pas disponible.
- Les prochaines étapes utiles : tester sur un petit jeu de vrais textes annotés à la main, mesurer les quasi-doublons, et entraîner le modèle final avec le découpage par phrase de base.
