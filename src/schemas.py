"""
Schémas Pydantic pour la validation stricte des requêtes, fichiers et réponses de l'API.
"""

from enum import Enum
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field, field_validator, model_validator

ALLOWED_IMAGE_TYPES = {
    "image/png", "image/jpeg", "image/jpg", "image/gif",
    "image/bmp", "image/tiff", "image/webp",
}
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".tif", ".webp"}

ALLOWED_AUDIO_TYPES = {
    "audio/wav", "audio/x-wav", "audio/wave",
    "audio/mpeg", "audio/mp3", "audio/mp4",
    "audio/ogg", "audio/flac", "audio/x-flac",
}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 Mo


class Sentiment(str, Enum):
    positif = "positif"
    negatif = "negatif"
    neutre = "neutre"


class Source(str, Enum):
    text = "text"
    image = "image"
    audio = "audio"


class TextRequest(BaseModel):
    texte: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Texte de l'avis client à analyser.",
        examples=["Produit conforme à la description, livraison super rapide !"],
    )

    @field_validator("texte")
    @classmethod
    def texte_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Le texte ne peut pas être vide ou ne contenir que des espaces.")
        return stripped


class FileUploadMetadata(BaseModel):
    """Validation Pydantic rigoureuse du format, type MIME et taille d'un fichier entrant."""

    filename: Optional[str] = None
    content_type: str
    size_bytes: int = Field(..., gt=0, le=MAX_FILE_SIZE_BYTES)
    expected_kind: str = Field(..., pattern="^(image|audio)$")

    @field_validator("size_bytes")
    @classmethod
    def check_size(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Le fichier téléversé est vide (0 octet).")
        if v > MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"Fichier trop volumineux ({v} octets). Taille maximale autorisée : {MAX_FILE_SIZE_BYTES} octets."
            )
        return v

    @model_validator(mode="after")
    def validate_mime_and_extension(self) -> "FileUploadMetadata":
        ext = Path(self.filename or "").suffix.lower()
        ct = (self.content_type or "").lower().strip()

        if self.expected_kind == "image":
            valid_ct = ct in ALLOWED_IMAGE_TYPES
            valid_ext = ext in ALLOWED_IMAGE_EXTENSIONS if ext else True
            if ct == "application/octet-stream" and ext in ALLOWED_IMAGE_EXTENSIONS:
                valid_ct = True
            if not valid_ct or not valid_ext:
                raise ValueError(
                    f"Format d'image non supporté (content_type='{ct}', ext='{ext}'). "
                    f"Types acceptés : {sorted(ALLOWED_IMAGE_TYPES)}"
                )
        elif self.expected_kind == "audio":
            valid_ct = ct in ALLOWED_AUDIO_TYPES
            valid_ext = ext in ALLOWED_AUDIO_EXTENSIONS if ext else True
            if ct == "application/octet-stream" and ext in ALLOWED_AUDIO_EXTENSIONS:
                valid_ct = True
            if not valid_ct or not valid_ext:
                raise ValueError(
                    f"Format audio non supporté (content_type='{ct}', ext='{ext}'). "
                    f"Types acceptés : {sorted(ALLOWED_AUDIO_TYPES)}"
                )
        return self


class PredictionResponse(BaseModel):
    source: Source
    texte_extrait: str = Field(description="Texte brut utilisé pour la classification.")
    sentiment_predit: Sentiment = Field(description="Sentiment prédit : positif, negatif ou neutre.")
    confiance: float = Field(ge=0.0, le=1.0, description="Score de confiance entre 0 et 1.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "source": "text",
                "texte_extrait": "Produit excellent, livraison rapide !",
                "sentiment_predit": "positif",
                "confiance": 0.89,
            }
        }
    }


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    ocr_available: bool
    asr_available: bool
    version: str
