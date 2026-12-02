"""Chemins et constantes partagés par tous les scripts.

Les chemins sont calculés à partir de l'emplacement de ce fichier : les scripts
fonctionnent donc quel que soit le dossier depuis lequel on les lance.
"""
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]      # .../projet ML
REPO_ROOT = ML_DIR.parent                          # racine du dépôt

# Entrées
AGENT_OUTPUT_DIR = REPO_ROOT / "AI_agent" / "output"
AGENT_SOURCE = AGENT_OUTPUT_DIR / "dataset.csv"
ARCHIVE_SOURCE = AGENT_OUTPUT_DIR / "arabic_topic_emotion_dataset_50000.csv"
AGENT_MANIFEST = AGENT_OUTPUT_DIR / "dataset_sources.csv"

# Données préparées
DATA_DIR = ML_DIR / "data"
DATASET_FILE = DATA_DIR / "dataset_nettoye.csv"

# Modèle
MODELS_DIR = ML_DIR / "models"
MODEL_FILE = MODELS_DIR / "modele_final.joblib"

# Rapports générés par les scripts (ne pas éditer à la main)
REPORTS_DIR = ML_DIR / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
ERRORS_DIR = REPORTS_DIR / "errors"
FIG_EXPLORATION_DIR = REPORTS_DIR / "figures" / "exploration"
FIG_MODEL_DIR = REPORTS_DIR / "figures" / "modele"

SEED = 42
VALID_TOPICS = {"sport", "economy", "politics", "religion", "technology", "health"}
VALID_EMOTIONS = {"joy", "anger", "sadness", "hope", "neutral"}
EXPECTED_COLUMNS = ["id", "text", "topic", "emotion"]


def ensure_dirs() -> None:
    """Crée les dossiers de sortie s'ils n'existent pas."""
    for directory in (DATA_DIR, MODELS_DIR, METRICS_DIR, ERRORS_DIR,
                      FIG_EXPLORATION_DIR, FIG_MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
