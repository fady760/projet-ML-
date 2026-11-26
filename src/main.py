"""
Étape 3 — API REST FastAPI : Classifieur de Sentiment Multi-source.

Routes :
  GET  /health           — État du service, modèle, OCR et ASR
  POST /predict/text     — Prédiction depuis texte JSON
  POST /predict/image    — Prédiction depuis image multipart (OCR -> Modèle texte)
  POST /predict/audio    — Prédiction depuis audio multipart (ASR -> Modèle texte)
  POST /predict          — Détection automatique du type d'entrée
"""

import json
import logging
import mimetypes
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.asr_pipeline import (  # noqa: E402
    InvalidAudioError,
    _try_import_faster_whisper,
    _try_import_openai_whisper,
    transcribe_audio,
)
from src.ocr_pipeline import (  # noqa: E402
    TESSERACT_AVAILABLE,
    InvalidImageError,
    extract_text_from_image,
)
from src.predict import predictor  # noqa: E402
from src.schemas import (  # noqa: E402
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_AUDIO_TYPES,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_IMAGE_TYPES,
    FileUploadMetadata,
    HealthResponse,
    PredictionResponse,
    Source,
    TextRequest,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        predictor.load()
        log.info("Modèle de sentiment chargé au démarrage.")
    except FileNotFoundError as exc:
        log.error("Modèle non trouvé au démarrage : %s", exc)
    yield


app = FastAPI(
    title="Classifieur de Sentiment Multi-source",
    description=(
        "API REST unifiée en cascade pour prédire le sentiment (`positif`, `negatif`, `neutre`) "
        "d'avis clients e-commerce à partir de **texte**, d'**images** (OCR `pytesseract`) "
        "ou de **fichiers audio** (ASR `Whisper`)."
    ),
    version="1.0.0",
    lifespan=lifespan,
    contact={"name": "Projet ML — E-commerce Customer Voice"},
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_upload(file: UploadFile, payload: bytes, expected_kind: str) -> None:
    """Valide le fichier téléversé via le schéma Pydantic FileUploadMetadata."""
    if len(payload) == 0:
        raise HTTPException(
            status_code=422,
            detail="Le fichier téléversé est vide (0 octet).",
        )
    try:
        FileUploadMetadata(
            filename=file.filename,
            content_type=file.content_type or "",
            size_bytes=len(payload),
            expected_kind=expected_kind,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()[0]["msg"]) from exc


def _classify_extracted(source: Source, text: str) -> PredictionResponse:
    try:
        result = predictor.predict(text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {exc}") from exc

    return PredictionResponse(
        source=source,
        texte_extrait=text,
        sentiment_predit=result.sentiment_predit,
        confiance=result.confiance,
    )


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health_check():
    """Vérifie que l'API est en ligne et que le modèle ainsi que les pipelines OCR/ASR sont prêts."""
    asr_ready = (_try_import_faster_whisper() is not None) or (_try_import_openai_whisper() is not None)
    return HealthResponse(
        status="ok",
        model_loaded=predictor._loaded,
        ocr_available=TESSERACT_AVAILABLE,
        asr_available=asr_ready,
        version="1.0.0",
    )


@app.post("/predict/text", response_model=PredictionResponse, tags=["Prédiction"])
async def predict_text(body: TextRequest):
    """Prédit le sentiment d'un avis client fourni au format JSON."""
    return _classify_extracted(Source.text, body.texte)


@app.post("/predict/image", response_model=PredictionResponse, tags=["Prédiction"])
async def predict_image(file: UploadFile = File(...)):
    """Extrait le texte d'une image via OCR (`pytesseract`) puis prédit le sentiment."""
    image_bytes = await file.read()
    _validate_upload(file, image_bytes, expected_kind="image")

    try:
        extracted_text = extract_text_from_image(image_bytes)
    except InvalidImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur OCR : {exc}") from exc

    if not extracted_text.strip():
        raise HTTPException(
            status_code=422,
            detail="Aucun texte extrait de l'image. Vérifiez la netteté ou le contenu.",
        )

    return _classify_extracted(Source.image, extracted_text)


@app.post("/predict/audio", response_model=PredictionResponse, tags=["Prédiction"])
async def predict_audio(file: UploadFile = File(...)):
    """Transcrit un fichier audio (`.wav`, `.mp3`, etc.) en texte puis prédit le sentiment."""
    audio_bytes = await file.read()
    _validate_upload(file, audio_bytes, expected_kind="audio")

    try:
        transcribed_text = transcribe_audio(audio_bytes, filename=file.filename)
    except InvalidAudioError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur ASR : {exc}") from exc

    if not transcribed_text.strip():
        raise HTTPException(
            status_code=422,
            detail="Aucun texte transcrit depuis l'audio. Vérifiez la qualité du fichier.",
        )

    return _classify_extracted(Source.audio, transcribed_text)


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"])
async def predict_auto(request: Request):
    """
    Détection automatique du type d'entrée :
    - `application/json` avec `{"texte": "..."}` -> pipeline texte
    - `multipart/form-data` avec champ `file` (image ou audio) ou champ `texte` -> pipeline adapté
    """
    ct = request.headers.get("content-type", "").lower()

    if "application/json" in ct:
        body_bytes = await request.body()
        try:
            raw_json = json.loads(body_bytes)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail="Corps JSON invalide.") from exc
        if not isinstance(raw_json, dict):
            raise HTTPException(status_code=422, detail="Le corps JSON doit être un objet.")
        try:
            req = TextRequest(**raw_json)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        return await predict_text(req)

    if "multipart/form-data" in ct or "application/x-www-form-urlencoded" in ct:
        form = await request.form()
        texte_field = form.get("texte")
        if isinstance(texte_field, str):
            try:
                req = TextRequest(texte=texte_field)
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=exc.errors()) from exc
            return await predict_text(req)

        file = form.get("file")
        if file is None or not hasattr(file, "read"):
            raise HTTPException(
                status_code=422,
                detail="Champ 'file' (image/audio) ou 'texte' requis dans le formulaire.",
            )

        mime = (file.content_type or "").lower()
        ext = Path(file.filename or "").suffix.lower()
        guessed, _ = mimetypes.guess_type(file.filename or "")
        effective_mime = mime if mime and mime != "application/octet-stream" else (guessed or mime)

        if effective_mime in ALLOWED_IMAGE_TYPES or ext in ALLOWED_IMAGE_EXTENSIONS:
            return await predict_image(file)
        if effective_mime in ALLOWED_AUDIO_TYPES or ext in ALLOWED_AUDIO_EXTENSIONS:
            return await predict_audio(file)

        raise HTTPException(
            status_code=422,
            detail=f"Type de fichier non reconnu : '{mime}' ({file.filename}). Envoyez une image ou un fichier audio.",
        )

    raise HTTPException(
        status_code=422,
        detail="Content-Type non supporté. Utilisez 'application/json' ou 'multipart/form-data'.",
    )
