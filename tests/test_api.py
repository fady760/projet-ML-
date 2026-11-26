"""
Suite de tests automatisés — pytest + httpx / FastAPI TestClient.

Couvre :
  1. Tests unitaires : prétraitement, FrenchSentimentFeatures, schémas Pydantic,
     pipeline OCR (mock + erreur image invalide + réel), pipeline ASR (mock + erreur audio invalide).
  2. Tests d'intégration API : /health, /predict/text, /predict/image,
     /predict/audio, /predict (auto-détection), sur le vrai modèle entraîné
     + cas d'erreur 422 Unprocessable Entity.
"""

import io
import os
import sys
import wave
import struct
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_DIR = ROOT / "dataset_sentiment_ecommerce"

from src.features import FrenchSentimentFeatures, clean_text, strip_accents  # noqa: E402
from src.predict import PredictionResult, SentimentPredictor  # noqa: E402
from src.schemas import FileUploadMetadata, MAX_FILE_SIZE_BYTES, TextRequest  # noqa: E402
from src.ocr_pipeline import (  # noqa: E402
    TESSERACT_AVAILABLE,
    InvalidImageError,
    extract_text_from_image,
)
from src.asr_pipeline import (  # noqa: E402
    InvalidAudioError,
    _try_import_faster_whisper,
    transcribe_audio,
)


def _make_png_bytes(width: int = 120, height: int = 40) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _make_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))
    return buf.getvalue()


# ═════════════════════════════════════════════════════════════════════════════
# 1. TESTS UNITAIRES
# ═════════════════════════════════════════════════════════════════════════════

class TestTextPreprocessingAndFeatures:
    def test_lowercases_and_strips_accents(self):
        assert strip_accents("Très Déçu") == "Tres Decu"
        assert clean_text("PRODUIT Excellent !") == "produit excellent"

    def test_preserves_negations_for_sentiment(self):
        cleaned = clean_text("Le produit ne fonctionne pas du tout")
        assert "ne" in cleaned.split()
        assert "pas" in cleaned.split()

    def test_removes_grammatical_stopwords(self):
        cleaned = clean_text("le produit de la boutique est dans le colis")
        for sw in ("le", "de", "la", "est", "dans"):
            assert sw not in cleaned.split()

    def test_handles_empty_and_none(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_symbol_normalization(self):
        assert "etoile" in clean_text("★★★★★")
        assert "dixsurdix" in clean_text("Note 10/10")

    def test_lexicon_features_negation_inversion(self):
        ext = FrenchSentimentFeatures()
        pos_vec = ext.transform(["Produit parfait, je recommande vivement !"])[0]
        neg_vec = ext.transform(["Je ne recommande pas ce produit, pas satisfait."])[0]
        # col 0 = pos_ratio, col 1 = neg_ratio
        assert pos_vec[0] > pos_vec[1]
        assert neg_vec[1] > neg_vec[0]

    def test_lexicon_features_no_refund_stays_negative(self):
        ext = FrenchSentimentFeatures()
        vec = ext.transform(["Aucun remboursement reçu à ce jour, erreur de facturation."])[0]
        assert vec[1] > vec[0]


class TestPydanticSchemas:
    def test_text_request_strips_valid_text(self):
        req = TextRequest(texte="  Super produit !  ")
        assert req.texte == "Super produit !"

    def test_text_request_rejects_blank(self):
        with pytest.raises(ValidationError):
            TextRequest(texte="    ")

    def test_file_metadata_accepts_valid_image_and_audio(self):
        m_img = FileUploadMetadata(
            filename="avis.png", content_type="image/png", size_bytes=1024, expected_kind="image"
        )
        m_aud = FileUploadMetadata(
            filename="voix.mp3", content_type="audio/mpeg", size_bytes=2048, expected_kind="audio"
        )
        assert m_img.expected_kind == "image"
        assert m_aud.expected_kind == "audio"

    def test_file_metadata_rejects_invalid_mime_and_oversize(self):
        with pytest.raises(ValidationError):
            FileUploadMetadata(
                filename="doc.pdf", content_type="application/pdf", size_bytes=100, expected_kind="image"
            )
        with pytest.raises(ValidationError):
            FileUploadMetadata(
                filename="huge.png",
                content_type="image/png",
                size_bytes=MAX_FILE_SIZE_BYTES + 1,
                expected_kind="image",
            )


class TestOCRPipeline:
    def test_extract_text_with_mocked_pytesseract(self):
        import src.ocr_pipeline as ocr_mod
        mock_tess = MagicMock()
        mock_tess.image_to_string.return_value = "CAPTURE AVIS CLIENT — I01.png\nLivraison rapide et produit parfait !"

        with patch.object(ocr_mod, "TESSERACT_AVAILABLE", True), \
             patch.dict(sys.modules, {"pytesseract": mock_tess}):
            text = extract_text_from_image(_make_png_bytes())

        assert text == "Livraison rapide et produit parfait !"
        mock_tess.image_to_string.assert_called_once()

    def test_extract_text_fallback_when_tesseract_unavailable(self):
        import src.ocr_pipeline as ocr_mod
        with patch.object(ocr_mod, "TESSERACT_AVAILABLE", False):
            text = extract_text_from_image(_make_png_bytes())
        assert "OCR non disponible" in text

    def test_corrupt_image_raises_invalid_image_error(self):
        with pytest.raises(InvalidImageError):
            extract_text_from_image(b"not-an-image-bytes")

    @pytest.mark.skipif(not TESSERACT_AVAILABLE, reason="Tesseract-OCR non installé")
    def test_real_ocr_on_dataset_image(self):
        sample = DATASET_DIR / "images" / "I01.png"
        text = extract_text_from_image(sample)
        assert "Livraison express" in text
        assert "parfait" in text


class TestASRPipeline:
    def test_transcribe_with_mocked_faster_whisper(self):
        import src.asr_pipeline as asr_mod
        seg = MagicMock()
        seg.text = "Bonjour je suis ravi de ma commande"
        mock_fw = MagicMock()
        mock_fw.transcribe.return_value = ([seg], MagicMock())

        with patch.object(asr_mod, "_get_faster_whisper_model", return_value=mock_fw):
            text = transcribe_audio(_make_wav_bytes(), filename="sample.wav")

        assert text == "Bonjour je suis ravi de ma commande"

    def test_transcribe_fallback_when_no_asr_engine(self):
        import src.asr_pipeline as asr_mod
        with patch.object(asr_mod, "_get_faster_whisper_model", return_value=None), \
             patch.object(asr_mod, "_try_import_openai_whisper", return_value=None):
            text = transcribe_audio(_make_wav_bytes())
        assert "ASR non disponible" in text

    def test_corrupt_audio_raises_invalid_audio_error(self):
        if _try_import_faster_whisper() is None:
            pytest.skip("faster-whisper non installé")
        with pytest.raises(InvalidAudioError):
            transcribe_audio(b"corrupt-audio-payload", filename="bad.wav")


class TestPredictionResult:
    def test_dataclass_fields(self):
        pr = PredictionResult(sentiment_predit="positif", confiance=0.95, texte_nettoye="produit parfait")
        assert pr.sentiment_predit == "positif"
        assert pr.confiance == 0.95
        assert pr.texte_nettoye == "produit parfait"


# ═════════════════════════════════════════════════════════════════════════════
# 2. TESTS D'INTÉGRATION API (FastAPI TestClient / httpx)
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def client():
    """Client HTTP d'intégration chargé avec le vrai modèle entraîné (.pkl)."""
    from fastapi.testclient import TestClient
    import src.main as app_module

    with TestClient(app_module.app) as tc:
        yield tc


class TestHealthEndpoint:
    def test_health_ok_and_model_loaded(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert "ocr_available" in body
        assert "asr_available" in body
        assert body["version"] == "1.0.0"


class TestPredictTextEndpoint:
    @pytest.mark.parametrize("texte,expected", [
        ("Produit conforme à la description, livraison super rapide en 24h, je recommande vivement !", "positif"),
        ("Article reçu cassé et le service client ne répond pas depuis une semaine. Très déçu.", "negatif"),
        ("Le colis est arrivé dans les délais annoncés. L'emballage est standard.", "neutre"),
        ("Je ne recommande pas ce produit, je ne suis pas satisfait du tout !", "negatif"),
        ("je deteste ce produit", "negatif"),
        ("j'adore ce produit, il est génial !", "positif"),
        ("le produit fonctionne correctement", "neutre"),
    ])
    def test_predict_text_sentiments(self, client, texte, expected):
        r = client.post("/predict/text", json={"texte": texte})
        assert r.status_code == 200
        body = r.json()
        assert set(body.keys()) == {"source", "texte_extrait", "sentiment_predit", "confiance"}
        assert body["source"] == "text"
        assert body["texte_extrait"] == texte
        assert body["sentiment_predit"] == expected
        assert 0.0 <= body["confiance"] <= 1.0

    @pytest.mark.parametrize("payload", [
        {"texte": ""},
        {"texte": "   \t\n  "},
        {},
        {"wrong_key": "Produit super"},
        {"texte": "a" * 5001},
    ])
    def test_predict_text_invalid_422(self, client, payload):
        r = client.post("/predict/text", json=payload)
        assert r.status_code == 422


class TestPredictImageEndpoint:
    def test_valid_image_mocked_ocr(self, client):
        import src.main as app_module
        with patch.object(app_module, "extract_text_from_image", return_value="Superbe produit, livraison express !"):
            r = client.post(
                "/predict/image",
                files={"file": ("avis.png", _make_png_bytes(), "image/png")},
            )
        assert r.status_code == 200
        body = r.json()
        assert set(body.keys()) == {"source", "texte_extrait", "sentiment_predit", "confiance"}
        assert body["source"] == "image"
        assert body["sentiment_predit"] == "positif"

    @pytest.mark.skipif(not TESSERACT_AVAILABLE, reason="Tesseract-OCR non installé")
    @pytest.mark.parametrize("filename,expected", [
        ("I01.png", "positif"),
        ("I02.png", "negatif"),
        ("I03.png", "neutre"),
    ])
    def test_real_dataset_images_end_to_end(self, client, filename, expected):
        img_bytes = (DATASET_DIR / "images" / filename).read_bytes()
        r = client.post(
            "/predict/image",
            files={"file": (filename, img_bytes, "image/png")},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["source"] == "image"
        assert body["sentiment_predit"] == expected
        assert 0.0 <= body["confiance"] <= 1.0

    def test_invalid_mime_422(self, client):
        r = client.post(
            "/predict/image",
            files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
        )
        assert r.status_code == 422

    def test_empty_image_422(self, client):
        r = client.post(
            "/predict/image",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert r.status_code == 422

    def test_corrupt_image_bytes_422(self, client):
        r = client.post(
            "/predict/image",
            files={"file": ("corrupt.png", b"not-valid-png-data", "image/png")},
        )
        assert r.status_code == 422

    def test_oversized_image_422(self, client):
        big_payload = b"\x89PNG" + b"\x00" * (MAX_FILE_SIZE_BYTES + 10)
        r = client.post(
            "/predict/image",
            files={"file": ("huge.png", big_payload, "image/png")},
        )
        assert r.status_code == 422

    def test_blank_ocr_text_422(self, client):
        import src.main as app_module
        with patch.object(app_module, "extract_text_from_image", return_value="   "):
            r = client.post(
                "/predict/image",
                files={"file": ("blank.png", _make_png_bytes(), "image/png")},
            )
        assert r.status_code == 422


class TestPredictAudioEndpoint:
    def test_valid_audio_mocked_asr(self, client):
        import src.main as app_module
        with patch.object(app_module, "transcribe_audio", return_value="C'est scandaleux, article défectueux !"):
            r = client.post(
                "/predict/audio",
                files={"file": ("avis.wav", _make_wav_bytes(), "audio/wav")},
            )
        assert r.status_code == 200
        body = r.json()
        assert set(body.keys()) == {"source", "texte_extrait", "sentiment_predit", "confiance"}
        assert body["source"] == "audio"
        assert body["sentiment_predit"] == "negatif"

    @pytest.mark.skipif(_try_import_faster_whisper() is None, reason="faster-whisper non installé")
    def test_real_dataset_audio_end_to_end(self, client):
        audio_bytes = (DATASET_DIR / "audios" / "A01.mp3").read_bytes()
        r = client.post(
            "/predict/audio",
            files={"file": ("A01.mp3", audio_bytes, "audio/mpeg")},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["source"] == "audio"
        assert "ravi" in body["texte_extrait"].lower() or "magnifique" in body["texte_extrait"].lower()
        assert body["sentiment_predit"] == "positif"

    def test_invalid_mime_422(self, client):
        r = client.post(
            "/predict/audio",
            files={"file": ("note.txt", b"bonjour", "text/plain")},
        )
        assert r.status_code == 422

    def test_empty_audio_422(self, client):
        r = client.post(
            "/predict/audio",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert r.status_code == 422

    def test_corrupt_audio_422(self, client):
        if _try_import_faster_whisper() is None:
            pytest.skip("faster-whisper non installé")
        r = client.post(
            "/predict/audio",
            files={"file": ("corrupt.wav", b"not-a-valid-wav-stream", "audio/wav")},
        )
        assert r.status_code == 422

    def test_empty_asr_transcript_422(self, client):
        import src.main as app_module
        with patch.object(app_module, "transcribe_audio", return_value=" "):
            r = client.post(
                "/predict/audio",
                files={"file": ("silent.wav", _make_wav_bytes(), "audio/wav")},
            )
        assert r.status_code == 422


class TestPredictAutoEndpoint:
    def test_auto_json_text(self, client):
        r = client.post("/predict", json={"texte": "Excellent rapport qualité-prix, je recommande."})
        assert r.status_code == 200
        body = r.json()
        assert body["source"] == "text"
        assert body["sentiment_predit"] == "positif"

    def test_auto_multipart_text(self, client):
        r = client.post("/predict", data={"texte": "Colis livré ce matin, conforme à la photo."})
        assert r.status_code == 200
        assert r.json()["source"] == "text"
        assert r.json()["sentiment_predit"] == "neutre"

    def test_auto_multipart_image(self, client):
        import src.main as app_module
        with patch.object(app_module, "extract_text_from_image", return_value="Service exemplaire, merci !"):
            r = client.post("/predict", files={"file": ("img.png", _make_png_bytes(), "image/png")})
        assert r.status_code == 200
        assert r.json()["source"] == "image"
        assert r.json()["sentiment_predit"] == "positif"

    def test_auto_multipart_audio(self, client):
        import src.main as app_module
        with patch.object(app_module, "transcribe_audio", return_value="Produit inutilisable, remboursement svp."):
            r = client.post("/predict", files={"file": ("voice.wav", _make_wav_bytes(), "audio/wav")})
        assert r.status_code == 200
        assert r.json()["source"] == "audio"
        assert r.json()["sentiment_predit"] == "negatif"

    def test_auto_invalid_json_422(self, client):
        r = client.post(
            "/predict",
            content=b"{invalid json",
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 422

    def test_auto_missing_fields_422(self, client):
        r = client.post("/predict", json={"other": "value"})
        assert r.status_code == 422

    def test_auto_unsupported_file_type_422(self, client):
        r = client.post("/predict", files={"file": ("archive.zip", b"PK\x03\x04", "application/zip")})
        assert r.status_code == 422

    def test_auto_unsupported_content_type_422(self, client):
        r = client.post("/predict", content=b"raw", headers={"Content-Type": "text/plain"})
        assert r.status_code == 422
