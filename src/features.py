"""
Prétraitement linguistique, descripteurs lexicaux et représentations sémantiques
(Embeddings MiniLM + Transformer Sentiment ONNX) pour le français e-commerce.
Partagé de manière identique entre l'entraînement (train.py) et l'inférence (predict.py).
"""

import logging
import re
import unicodedata
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import normalize

log = logging.getLogger(__name__)

# Caches processus pour les sessions ONNX (évite de recharger ou sérialiser les poids dans .pkl)
_ONNX_CACHE: dict[str, tuple] = {}

MINILM_REPO = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
DISTIL_SENT_REPO = "Xenova/distilbert-base-multilingual-cased-sentiments-student"

# Stop-words purement grammaticaux : on préserve volontairement les négations
# (ne, pas, plus, jamais, non, aucun, sans) et les intensifieurs (très, super, bien).
FRENCH_STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l",
    "et", "en", "a", "au", "aux", "ce", "cet", "cette", "ces",
    "il", "elle", "ils", "elles", "je", "tu", "nous", "vous", "on",
    "se", "sa", "son", "ses", "mon", "ma", "mes", "ton", "ta", "tes",
    "y", "lui", "leur", "leurs", "que", "qui", "quoi", "dont", "ou",
    "par", "pour", "sur", "sous", "avec", "dans", "est", "sont", "ete",
    "ai", "as", "avons", "avez", "ont", "suis", "es", "sommes", "etes",
    "qu", "c", "j", "m", "n", "s", "t", "me", "te", "votre",
}

POS_WORDS = {
    "excellent", "excellente", "excellents", "parfait", "parfaite", "parfaits",
    "super", "superbe", "magnifique", "genial", "geniale", "impeccable", "fiable",
    "satisfait", "satisfaite", "satisfaction", "recommande", "recommanderai",
    "recommander", "bravo", "merci", "ravi", "ravie", "bluffe", "bluffee",
    "apprecie", "appreciee", "exemplaire", "imbattable", "elegant", "elegante",
    "fluide", "intuitive", "soigne", "soignee", "cadeau", "rapide", "rapidite",
    "express", "vite", "gentillesse", "reactivite", "incroyable", "meritees",
    "heureux", "clientheureux", "etoile", "etoiles", "dixsurdix", "cinqsurcinq",
    "top", "agreable", "aime", "adore", "vivement", "fermes", "attention",
    "performances", "efficace", "solide", "reussi", "bon", "bonne",
}

NEG_WORDS = {
    "casse", "cassee", "decu", "decue", "arnaque", "mauvais", "mauvaise",
    "fragile", "fissure", "retard", "erreur", "impossible", "complique",
    "compliquee", "fuyez", "defectueux", "defectueuse", "inutilisable",
    "inadmissible", "injoignable", "scandaleux", "scandaleuse", "mecontent",
    "mecontente", "ecrase", "ecrasee", "manquant", "manquante", "litige",
    "reclamation", "remboursement", "incompatibilite", "panne", "probleme",
    "problemes", "nul", "nulle", "pire", "horrible", "mediocre", "honteux",
    "honte", "catastrophe", "ouvert", "attente", "debite", "facturation",
    "abime", "abimee", "inutile", "decevant", "decevante", "lent", "lente",
    "defaut", "deteste", "hais", "eviter",
}

NEGATABLE_DEFECT_WORDS = {
    "casse", "cassee", "decu", "decue", "mauvais", "mauvaise",
    "probleme", "problemes", "defaut", "panne", "erreur", "retard", "abime",
}

NEU_WORDS = {
    "conforme", "standard", "correct", "correcte", "notice", "catalogue",
    "specifications", "dimensions", "relais", "suivi", "statut", "poids",
    "confirmation", "recupere", "receptionnee", "terminee", "indique", "prevu",
    "annonces", "effectuee", "depose", "correspond", "particulier", "signaler",
    "semaine", "matin", "validation", "commande", "exactes", "installation",
    "realisee", "cable", "usb", "modele", "ordre",
}

NEGATION_WORDS = {"ne", "pas", "non", "aucun", "aucune", "jamais", "rien", "personne", "peu", "guere"}

POS_PHRASES = [
    "sans hesiter", "yeux fermes", "cinq etoiles", "5 etoiles", "rapport qualite",
    "tres satisfait", "tres ravi", "vraiment ravi", "vraiment ravie", "tres vite",
    "tres fiable", "tres appreciee", "tres rapide", "super rapide", "sans souci",
    "sans probleme", "sans defaut", "pas mal",
]

NEG_PHRASES = [
    "ne repond", "ne tient", "ne fonctionne", "ne s allume", "ne allume",
    "non respecte", "non mentionnee", "pas du tout", "aucun remboursement",
    "aucune explication", "personne ne repond", "deux fois", "plus d un mois",
    "ne marche", "pas satisfait", "pas content", "pas terrible", "ne recommande pas",
]

NEU_PHRASES = [
    "sans plus", "rien de particulier", "dans les delais", "comme prevu",
    "comme indique", "bon de commande", "point relais", "livraison terminee",
]


def strip_accents(text: str) -> str:
    """Supprime les diacritiques Unicode afin d'unifier l'OCR bruité et les textes natifs."""
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )


def _normalize_symbols(text: str) -> str:
    """Convertit les symboles de notation courants en jetons textuels explicites."""
    return (
        text.replace("★", " etoile ")
        .replace("10/10", " dixsurdix ")
        .replace("5/5", " cinqsurcinq ")
    )


def clean_text(text: str) -> str:
    """Nettoyage minimal du texte : minuscules, normalisation accents/symboles et filtrage stop-words."""
    if not isinstance(text, str):
        return ""
    normalized = strip_accents(_normalize_symbols(text.lower()))
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    tokens = [
        tok for tok in normalized.split()
        if tok not in FRENCH_STOPWORDS and len(tok) > 1
    ]
    return " ".join(tokens)


def _load_onnx_bundle(repo_id: str, pad_id: int, pad_token: str):
    """Charge paresseusement un tokenizer + session ONNX (cache local prioritaire)."""
    if repo_id in _ONNX_CACHE:
        return _ONNX_CACHE[repo_id]

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    def _fetch(filename: str) -> str:
        try:
            return hf_hub_download(repo_id, filename, local_files_only=True)
        except Exception:
            return hf_hub_download(repo_id, filename)

    tok_path = _fetch("tokenizer.json")
    model_path = _fetch("onnx/model_int8.onnx")

    tok = Tokenizer.from_file(tok_path)
    tok.enable_truncation(max_length=128)
    tok.enable_padding(pad_id=pad_id, pad_token=pad_token)
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in sess.get_inputs()]

    _ONNX_CACHE[repo_id] = (tok, sess, input_names)
    return tok, sess, input_names


class MiniLMEmbeddingTransformer(BaseEstimator, TransformerMixin):
    """
    Encodeur d'embeddings sémantiques multilingues (384 dimensions) basé sur
    `paraphrase-multilingual-MiniLM-L12-v2` (ONNX int8), pour généraliser à tout
    vocabulaire français hors échantillon d'entraînement.
    """

    def __init__(self, repo_id: str = MINILM_REPO):
        self.repo_id = repo_id

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        texts = [str(t) if t is not None else "" for t in X]
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        try:
            tok, sess, input_names = _load_onnx_bundle(self.repo_id, pad_id=1, pad_token="<pad>")
        except Exception as exc:
            log.warning("MiniLM ONNX indisponible (%s), repli vecteurs nuls.", exc)
            return np.zeros((len(texts), 384), dtype=np.float32)

        encs = tok.encode_batch(texts)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)

        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        token_embs = sess.run(None, feed)[0]
        mask = attention_mask[:, :, None].astype(np.float32)
        pooled = (token_embs * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        return normalize(pooled, norm="l2")


class MultilingualSentimentTransformer(BaseEstimator, TransformerMixin):
    """
    Extracteur de probabilités de polarité (positif, neutre, négatif) issues du modèle
    `distilbert-base-multilingual-cased-sentiments-student` (ONNX int8).
    """

    def __init__(self, repo_id: str = DISTIL_SENT_REPO):
        self.repo_id = repo_id

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        texts = [str(t) if t is not None else "" for t in X]
        if not texts:
            return np.zeros((0, 3), dtype=np.float32)

        try:
            tok, sess, _ = _load_onnx_bundle(self.repo_id, pad_id=0, pad_token="[PAD]")
        except Exception as exc:
            log.warning("DistilBERT Sentiment ONNX indisponible (%s), repli vecteurs nuls.", exc)
            return np.zeros((len(texts), 3), dtype=np.float32)

        encs = tok.encode_batch(texts)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)

        logits = sess.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})[0]
        exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (exp_l / exp_l.sum(axis=1, keepdims=True)).astype(np.float32)


class FrenchSentimentFeatures(BaseEstimator, TransformerMixin):
    """
    Extracteur scikit-learn de caractéristiques lexicales et de portée de négation
    pour le français e-commerce.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        features = []
        for raw in X:
            raw_str = str(raw) if raw is not None else ""
            has_emphatic_punct = 1.0 if ("!" in raw_str or "★" in raw_str or "10/10" in raw_str) else 0.0

            norm = strip_accents(_normalize_symbols(raw_str.lower()))
            norm_clean = re.sub(r"[^a-z0-9\s]", " ", norm)
            words = norm_clean.split()
            n_words = max(len(words), 1)

            pos_score = 0.0
            neg_score = 0.0
            neu_score = 0.0

            for idx, word in enumerate(words):
                prev_win = words[max(0, idx - 3):idx]
                next_win = words[idx + 1:min(len(words), idx + 3)]
                has_neg_before = any(nw in prev_win for nw in NEGATION_WORDS)

                if word in POS_WORDS:
                    if word == "bon" and next_win[:1] in (["de"], ["d"]):
                        continue
                    if has_neg_before or "pas" in next_win:
                        neg_score += 1.5
                    else:
                        pos_score += 1.0
                elif word in NEG_WORDS:
                    if word in NEGATABLE_DEFECT_WORDS and any(
                        nw in prev_win for nw in ("pas", "sans", "aucun", "aucune")
                    ):
                        pos_score += 0.5
                    else:
                        neg_score += 1.0
                elif word in NEU_WORDS:
                    neu_score += 1.0

            pos_score += sum(2.0 for phrase in POS_PHRASES if phrase in norm_clean)
            neg_score += sum(2.0 for phrase in NEG_PHRASES if phrase in norm_clean)
            neu_score += sum(2.0 for phrase in NEU_PHRASES if phrase in norm_clean)

            negation_count = sum(1 for w in words if w in NEGATION_WORDS)

            features.append([
                pos_score / n_words,
                neg_score / n_words,
                neu_score / n_words,
                float(pos_score > neg_score and pos_score > 0),
                float(neg_score > pos_score and neg_score > 0),
                float(neu_score > 0 and pos_score == 0 and neg_score == 0),
                negation_count / n_words,
                has_emphatic_punct,
            ])

        return np.array(features, dtype=np.float64)
