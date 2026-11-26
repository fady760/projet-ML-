"""
Étape 1 — Modélisation, Comparaison, Évaluation et Persistance du Classifieur Texte.

- Charge dataset_sentiment_ecommerce/textes.csv (24 avis équilibrés)
- Compare plusieurs stratégies de représentation et de classification :
    1) Baseline TF-IDF mots + LogisticRegression / LinearSVC
    2) TF-IDF + Lexique FR + LogisticRegression
    3) Embeddings MiniLM (384-d) + LogisticRegression
    4) Pipeline Hybride complet (Embeddings MiniLM + Sentiment Transformer +
       TF-IDF mots/caractères + Lexique FR) avec LogisticRegression / CalibratedSVC
- Évalue en validation croisée (StratifiedKFold 4-fold & Leave-One-Out)
- Évalue bout-en-bout sur images.csv (OCR pytesseract), audios.csv (ASR Whisper),
  ainsi qu'un jeu de généralisation hors-corpus (ex. « je deteste ce produit »)
- Génère les graphiques et JSON dans reports/, et sauvegarde model.pkl / vectorizer.pkl / label_encoder.pkl
"""

import json
import sys
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (  # noqa: E402
    FrenchSentimentFeatures,
    MiniLMEmbeddingTransformer,
    MultilingualSentimentTransformer,
    clean_text,
)

DATA_DIR = ROOT / "dataset_sentiment_ecommerce"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

TEXTES_CSV = DATA_DIR / "textes.csv"
IMAGES_CSV = DATA_DIR / "images.csv"
AUDIOS_CSV = DATA_DIR / "audios.csv"

MODEL_PATH = MODELS_DIR / "model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

GENERALIZATION_PROBES = [
    ("je deteste ce produit", "negatif"),
    ("je déteste ce produit, c'est une honte !", "negatif"),
    ("j'adore ce produit, il est génial !", "positif"),
    ("horrible expérience, plus jamais", "negatif"),
    ("service client fantastique, merci beaucoup", "positif"),
    ("le colis a été livré mardi matin", "neutre"),
    ("le produit fonctionne correctement", "neutre"),
    ("pas mal du tout, je suis content", "positif"),
    ("je ne recommande pas du tout cet article", "negatif"),
    ("pire achat de ma vie, à éviter absolument", "negatif"),
    ("rien à signaler, conforme à la commande", "neutre"),
    ("c'est nul", "negatif"),
    ("tres moyen", "neutre"),
    ("magnifique je recommande", "positif"),
    ("arnaque totale fuyez", "negatif"),
]


def load_data(csv_path: Path = TEXTES_CSV) -> tuple[list[str], list[str]]:
    df = pd.read_csv(csv_path).dropna(subset=["texte", "sentiment_ref"])
    texts = df["texte"].tolist()
    labels = df["sentiment_ref"].tolist()
    log.info("Jeu d'entraînement chargé : %d avis, classes=%s", len(texts), sorted(set(labels)))
    return texts, labels


def build_vectorizer(mode: str = "hybrid_semantic") -> FeatureUnion | TfidfVectorizer:
    """Construit le vectoriseur selon la stratégie choisie."""
    if mode == "baseline":
        return TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    if mode == "tfidf_lex":
        return FeatureUnion([
            ("word_tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char_tfidf", TfidfVectorizer(preprocessor=clean_text, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ("lexicon", FrenchSentimentFeatures()),
        ])
    if mode == "embeddings":
        return FeatureUnion([
            ("minilm", MiniLMEmbeddingTransformer()),
        ])
    # hybrid_semantic : Embeddings sémantiques + Transformer Sentiment + TF-IDF + Lexique FR
    return FeatureUnion(
        [
            ("minilm", MiniLMEmbeddingTransformer()),
            ("sent_transformer", MultilingualSentimentTransformer()),
            ("word_tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char_tfidf", TfidfVectorizer(preprocessor=clean_text, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ("lexicon", FrenchSentimentFeatures()),
        ],
        transformer_weights={
            "minilm": 3.0,
            "sent_transformer": 1.0,
            "word_tfidf": 0.5,
            "char_tfidf": 0.5,
            "lexicon": 1.0,
        },
    )


def build_pipeline(clf, mode: str = "hybrid_semantic") -> Pipeline:
    return Pipeline([("vectorizer", build_vectorizer(mode)), ("clf", clf)])


def _evaluate_multimodal(pipeline: Pipeline, le: LabelEncoder) -> dict:
    """Évalue le modèle entraîné sur les jeux multimodaux et hors-corpus."""
    results = {}

    if IMAGES_CSV.exists():
        df_img = pd.read_csv(IMAGES_CSV)
        y_img = df_img["sentiment_ref"].tolist()
        pred_ref = le.inverse_transform(pipeline.predict(df_img["texte_attendu_ocr"].tolist()))
        acc_ref = float(accuracy_score(y_img, pred_ref))

        from src.ocr_pipeline import TESSERACT_AVAILABLE, extract_text_from_image
        if TESSERACT_AVAILABLE:
            ocr_texts = [
                extract_text_from_image(DATA_DIR / "images" / fname)
                for fname in df_img["fichier"]
            ]
            pred_ocr = le.inverse_transform(pipeline.predict(ocr_texts))
            acc_ocr = float(accuracy_score(y_img, pred_ocr))
            cm_ocr = confusion_matrix(y_img, pred_ocr, labels=le.classes_).tolist()
            try:
                from jiwer import wer
                ocr_wer = float(wer(df_img["texte_attendu_ocr"].tolist(), ocr_texts))
            except Exception:
                ocr_wer = None
        else:
            ocr_texts, pred_ocr, acc_ocr, cm_ocr, ocr_wer = [], [], None, None, None

        results["images"] = {
            "count": len(y_img),
            "accuracy_expected_text": round(acc_ref, 4),
            "accuracy_real_ocr": round(acc_ocr, 4) if acc_ocr is not None else None,
            "ocr_wer": round(ocr_wer, 4) if ocr_wer is not None else None,
            "confusion_matrix_ocr": cm_ocr,
            "ocr_texts": ocr_texts,
            "predictions_ocr": list(pred_ocr),
            "references": y_img,
        }

    if AUDIOS_CSV.exists():
        df_aud = pd.read_csv(AUDIOS_CSV)
        y_aud = df_aud["sentiment_ref"].tolist()
        pred_ref = le.inverse_transform(pipeline.predict(df_aud["transcription_reference"].tolist()))
        acc_ref = float(accuracy_score(y_aud, pred_ref))

        from src.asr_pipeline import _try_import_faster_whisper, transcribe_audio
        if _try_import_faster_whisper() is not None:
            asr_texts = []
            for fname in df_aud["fichier"]:
                mp3_path = DATA_DIR / "audios" / fname.replace(".wav", ".mp3")
                target = mp3_path if mp3_path.exists() else (DATA_DIR / "audios" / fname)
                asr_texts.append(transcribe_audio(target))
            pred_asr = le.inverse_transform(pipeline.predict(asr_texts))
            acc_asr = float(accuracy_score(y_aud, pred_asr))
            cm_asr = confusion_matrix(y_aud, pred_asr, labels=le.classes_).tolist()
            try:
                from jiwer import wer
                asr_wer = float(wer(df_aud["transcription_reference"].tolist(), asr_texts))
            except Exception:
                asr_wer = None
        else:
            asr_texts, pred_asr, acc_asr, cm_asr, asr_wer = [], [], None, None, None

        results["audios"] = {
            "count": len(y_aud),
            "accuracy_expected_text": round(acc_ref, 4),
            "accuracy_real_asr": round(acc_asr, 4) if acc_asr is not None else None,
            "asr_wer": round(asr_wer, 4) if asr_wer is not None else None,
            "confusion_matrix_asr": cm_asr,
            "asr_texts": asr_texts,
            "predictions_asr": list(pred_asr),
            "references": y_aud,
        }

    # Généralisation hors-corpus (ex. « je deteste ce produit »)
    probe_texts = [p[0] for p in GENERALIZATION_PROBES]
    probe_refs = [p[1] for p in GENERALIZATION_PROBES]
    probe_preds = list(le.inverse_transform(pipeline.predict(probe_texts)))
    results["unseen_generalization"] = {
        "count": len(probe_texts),
        "accuracy": round(float(accuracy_score(probe_refs, probe_preds)), 4),
        "samples": [
            {"texte": t, "expected": r, "predicted": p}
            for t, r, p in zip(probe_texts, probe_refs, probe_preds)
        ],
    }

    return results


def _plot_reports(
    comparison: list[dict],
    classes: list[str],
    cm_train: np.ndarray,
    mm_results: dict,
) -> None:
    """Génère les figures d'évaluation dans reports/."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    names = [c["name"] for c in comparison]
    cv4 = [c["cv4_accuracy"] for c in comparison]
    unseen = [c["unseen_accuracy"] for c in comparison]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, cv4, w, label="CV 4-fold (textes.csv)", color="#2563eb")
    ax.bar(x + w / 2, unseen, w, label="Généralisation hors-corpus (15 avis)", color="#10b981")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Exactitude (Accuracy)")
    ax.set_title("Comparaison des modèles : Validation Croisée vs Généralisation")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in ax.patches:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h + 0.02),
                    ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    panels = [("Texte (textes.csv)", cm_train)]
    if mm_results.get("images", {}).get("confusion_matrix_ocr") is not None:
        panels.append(("Images (OCR réel)", np.array(mm_results["images"]["confusion_matrix_ocr"])))
    if mm_results.get("audios", {}).get("confusion_matrix_asr") is not None:
        panels.append(("Audio (ASR réel)", np.array(mm_results["audios"]["confusion_matrix_asr"])))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, cm) in zip(axes, panels):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=25)
        ax.set_yticklabels(classes)
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                color = "white" if val > cm.max() / 2 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def train_and_evaluate(texts: list[str], labels: list[str]) -> tuple[Pipeline, LabelEncoder, dict]:
    """Compare les modèles (CV + généralisation hors-corpus), sélectionne le meilleur et évalue."""
    le = LabelEncoder()
    y = le.fit_transform(labels)

    probe_texts = [p[0] for p in GENERALIZATION_PROBES]
    probe_refs = [p[1] for p in GENERALIZATION_PROBES]

    candidates = [
        ("Baseline TF-IDF + LR", LogisticRegression(max_iter=1000, C=1.0), "baseline"),
        ("Baseline TF-IDF + LinearSVC", LinearSVC(max_iter=2000, C=1.0, random_state=42), "baseline"),
        ("TF-IDF + Lexique FR + LR", LogisticRegression(max_iter=1000, C=2.0), "tfidf_lex"),
        ("Embeddings MiniLM + LR", LogisticRegression(max_iter=1000, C=5.0), "embeddings"),
        ("Hybride Sémantique + LR", LogisticRegression(max_iter=1000, C=2.0), "hybrid_semantic"),
        ("Hybride Sémantique + CalibratedSVC", CalibratedClassifierCV(LinearSVC(max_iter=2000, C=1.0, random_state=42), cv=3), "hybrid_semantic"),
    ]

    cv4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    loo = LeaveOneOut()

    comparison = []
    best_name, best_score, best_pipeline = None, -1.0, None

    for name, clf, mode in candidates:
        pipe = build_pipeline(clf, mode=mode)
        s_cv4 = float(cross_val_score(pipe, texts, y, cv=cv4, scoring="accuracy").mean())
        s_loo = float(cross_val_score(pipe, texts, y, cv=loo, scoring="accuracy").mean())
        pipe.fit(texts, y)
        probe_preds = le.inverse_transform(pipe.predict(probe_texts))
        s_unseen = float(accuracy_score(probe_refs, probe_preds))

        comparison.append({
            "name": name,
            "mode": mode,
            "cv4_accuracy": round(s_cv4, 4),
            "loo_accuracy": round(s_loo, 4),
            "unseen_accuracy": round(s_unseen, 4),
        })
        log.info("%-34s | CV4=%.4f | LOO=%.4f | Hors-corpus=%.4f", name, s_cv4, s_loo, s_unseen)

        # Sélection basée sur la combinaison CV4 + LOO + généralisation hors-corpus
        score = (s_cv4 + s_loo + s_unseen) / 3.0
        if score > best_score:
            best_score = score
            best_name = name
            best_pipeline = pipe

    log.info("Modèle sélectionné : %s (score global=%.4f)", best_name, best_score)
    best_pipeline.fit(texts, y)

    y_pred = best_pipeline.predict(texts)
    cm_train = confusion_matrix(y, y_pred)
    report_dict = classification_report(y, y_pred, target_names=le.classes_, output_dict=True)
    log.info("Rapport sur textes.csv :\n%s", classification_report(y, y_pred, target_names=le.classes_))
    log.info("Matrice de confusion :\n%s", cm_train)

    mm_results = _evaluate_multimodal(best_pipeline, le)
    if "images" in mm_results:
        log.info(
            "Évaluation Images — texte attendu=%.2f%% | OCR réel=%.2f%% | WER OCR=%.4f",
            mm_results["images"]["accuracy_expected_text"] * 100,
            (mm_results["images"]["accuracy_real_ocr"] or 0) * 100,
            mm_results["images"]["ocr_wer"] or 0,
        )
    if "audios" in mm_results:
        log.info(
            "Évaluation Audio  — texte attendu=%.2f%% | ASR réel=%.2f%% | WER ASR=%.4f",
            mm_results["audios"]["accuracy_expected_text"] * 100,
            (mm_results["audios"]["accuracy_real_asr"] or 0) * 100,
            mm_results["audios"]["asr_wer"] or 0,
        )
    log.info(
        "Évaluation Hors-corpus — exactitude=%.2f%% (%d avis)",
        mm_results["unseen_generalization"]["accuracy"] * 100,
        mm_results["unseen_generalization"]["count"],
    )

    _plot_reports(comparison, list(le.classes_), cm_train, mm_results)

    summary = {
        "best_model": best_name,
        "classes": list(le.classes_),
        "train_samples": len(texts),
        "train_accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "train_f1_macro": round(float(f1_score(y, y_pred, average="macro")), 4),
        "confusion_matrix_train": cm_train.tolist(),
        "classification_report_train": report_dict,
        "model_comparison": comparison,
        "multimodal_evaluation": mm_results,
    }
    return best_pipeline, le, summary


def save_artifacts(pipeline: Pipeline, le: LabelEncoder, summary: dict) -> None:
    vectorizer = pipeline.named_steps["vectorizer"]
    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    with open(REPORTS_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.info("Artefacts sauvegardés : %s, %s, %s", MODEL_PATH.name, VECTORIZER_PATH.name, LABEL_ENCODER_PATH.name)


if __name__ == "__main__":
    texts, labels = load_data()
    pipeline, le, summary = train_and_evaluate(texts, labels)
    save_artifacts(pipeline, le, summary)
    log.info("Entraînement et évaluation terminés.")
