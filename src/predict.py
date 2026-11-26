"""
Couche de prédiction unifiée — chargée une seule fois, réutilisée par l'API,
les modules OCR/ASR et les tests.
"""

import sys
import logging
from pathlib import Path
from dataclasses import dataclass

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import clean_text  # noqa: E402

MODELS_DIR = ROOT / "models"
log = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    sentiment_predit: str
    confiance: float
    texte_nettoye: str


class SentimentPredictor:
    """Prédicteur singleton — charge les artefacts sérialisés une fois pour toutes."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
            cls._instance._pipeline = None
            cls._instance._le = None
        return cls._instance

    def load(self) -> None:
        if self._loaded:
            return

        model_path = MODELS_DIR / "model.pkl"
        if not model_path.exists():
            alt_path = MODELS_DIR / "sentiment_model.pkl"
            if alt_path.exists():
                model_path = alt_path
            else:
                raise FileNotFoundError(
                    f"Modèle introuvable : {model_path}. "
                    "Veuillez d'abord exécuter `python src/train.py`."
                )

        le_path = MODELS_DIR / "label_encoder.pkl"
        if not le_path.exists():
            raise FileNotFoundError(f"Encodeur de labels introuvable : {le_path}.")

        self._pipeline = joblib.load(model_path)
        self._le = joblib.load(le_path)
        try:
            self._pipeline.predict(["warm-up"])
        except Exception:
            pass
        self._loaded = True
        log.info("Modèle de sentiment chargé depuis %s", model_path)

    def predict(self, text: str) -> PredictionResult:
        self.load()
        cleaned = clean_text(text)

        encoded = self._pipeline.predict([text])[0]
        label = self._le.inverse_transform([encoded])[0]

        if hasattr(self._pipeline, "predict_proba"):
            proba = self._pipeline.predict_proba([text])[0]
            confidence = float(np.max(proba))
        elif hasattr(self._pipeline, "decision_function"):
            dec = self._pipeline.decision_function([text])[0]
            exp_d = np.exp(dec - np.max(dec))
            proba = exp_d / exp_d.sum()
            confidence = float(np.max(proba))
        else:
            confidence = 1.0

        return PredictionResult(
            sentiment_predit=str(label),
            confiance=round(confidence, 4),
            texte_nettoye=cleaned,
        )


predictor = SentimentPredictor()
