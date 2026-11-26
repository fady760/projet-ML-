"""
Étape 2A — Module Image (OCR) :
Prend une image (chemin depuis images/, bytes ou PIL.Image), applique un
prétraitement Pillow puis pytesseract pour extraire le texte brut et l'envoyer
au classifieur de sentiment textuel.
"""

import io
import os
import re
import shutil
import logging
from pathlib import Path

from PIL import Image, ImageOps

log = logging.getLogger(__name__)


class InvalidImageError(ValueError):
    """Levée lorsque les octets fournis ne correspondent pas à une image valide."""


def _configure_tesseract() -> bool:
    """Localise tesseract.exe et configure TESSDATA_PREFIX si nécessaire."""
    try:
        import pytesseract
    except ImportError:
        return False

    candidates = [
        shutil.which("tesseract"),
        os.path.expandvars(r"%USERPROFILE%\scoop\shims\tesseract.exe"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            break

    # Configure TESSDATA_PREFIX for Scoop installations when not inherited
    if "TESSDATA_PREFIX" not in os.environ:
        scoop_tessdata = Path(os.path.expandvars(r"%USERPROFILE%\scoop\persist\tesseract\tessdata"))
        if scoop_tessdata.exists():
            os.environ["TESSDATA_PREFIX"] = str(scoop_tessdata)

    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


TESSERACT_AVAILABLE = _configure_tesseract()


def _open_image(image_input) -> Image.Image:
    """Charge et valide une image depuis bytes, chemin ou PIL.Image."""
    try:
        if isinstance(image_input, (bytes, bytearray)):
            img = Image.open(io.BytesIO(image_input))
            img.load()
        elif isinstance(image_input, (str, Path)):
            img = Image.open(image_input)
            img.load()
        elif isinstance(image_input, Image.Image):
            img = image_input.copy()
        else:
            raise TypeError(f"Type image_input non supporté : {type(image_input)}")
    except TypeError:
        raise
    except Exception as exc:
        raise InvalidImageError(f"Fichier image corrompu ou non reconnu : {exc}") from exc
    return img


def _preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """Convertit en RGB et agrandit légèrement les petites captures pour améliorer l'OCR."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    width, height = rgb.size
    if width < 600:
        scale = 2
        rgb = rgb.resize((width * scale, height * scale), Image.Resampling.LANCZOS)
    return rgb


def _clean_ocr_banner(raw_text: str) -> str:
    """Supprime l'en-tête synthétique 'CAPTURE AVIS CLIENT — ...' s'il est présent."""
    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip() and not re.match(r"^CAPTURE AVIS CLIENT\b", line.strip(), re.IGNORECASE)
    ]
    return " ".join(lines).strip()


def extract_text_from_image(image_input, strip_banner: bool = True) -> str:
    """
    Extrait le texte brut d'une image via pytesseract.

    Paramètres
    ----------
    image_input : PIL.Image.Image | bytes | str | Path
        Image source à analyser.
    strip_banner : bool
        Indique s'il faut retirer le bandeau d'en-tête synthétique éventuel.

    Retourne
    --------
    str
        Texte extrait de l'image.
    """
    img = _open_image(image_input)
    processed = _preprocess_for_ocr(img)

    if not TESSERACT_AVAILABLE:
        log.warning(
            "Tesseract-OCR introuvable. Installez Tesseract et pytesseract pour activer l'OCR."
        )
        return "[OCR non disponible — veuillez installer Tesseract-OCR]"

    import pytesseract
    custom_config = r"--oem 3 --psm 6"
    try:
        raw_text = pytesseract.image_to_string(processed, lang="fra+eng", config=custom_config)
    except Exception:
        raw_text = pytesseract.image_to_string(processed, config=custom_config)

    text = _clean_ocr_banner(raw_text) if strip_banner else raw_text.strip()
    log.info("OCR : %d caractères extraits", len(text))
    return text


def process_image_and_predict(image_input) -> dict:
    """
    Pipeline complet Étape 2 (Module Image) :
    Image -> OCR (pytesseract) -> Modèle de sentiment textuel.
    """
    from src.predict import predictor

    extracted_text = extract_text_from_image(image_input)
    if not extracted_text.strip():
        raise ValueError("Aucun texte exploitable détecté dans l'image.")
    result = predictor.predict(extracted_text)
    return {
        "source": "image",
        "texte_extrait": extracted_text,
        "sentiment_predit": result.sentiment_predit,
        "confiance": result.confiance,
    }
