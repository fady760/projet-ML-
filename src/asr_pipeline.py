"""
Étape 2B — Module Audio (ASR) :
Prend un fichier audio (.wav, .mp3, .ogg, .flac, .m4a), réalise la transcription
textuelle via faster-whisper + décodage PyAV en mémoire (ou openai-whisper en repli),
puis transmet le texte au modèle de classification de sentiment.
"""

import io
import os
import tempfile
import logging
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

_FASTER_WHISPER_MODEL = None
_OPENAI_WHISPER_MODEL = None


class InvalidAudioError(ValueError):
    """Levée lorsque le flux audio ne peut pas être décodé."""


def _try_import_faster_whisper():
    try:
        from faster_whisper import WhisperModel
        return WhisperModel
    except ImportError:
        return None


def _try_import_openai_whisper():
    try:
        import whisper
        return whisper
    except ImportError:
        return None


def _get_faster_whisper_model(model_size: str = "base"):
    global _FASTER_WHISPER_MODEL
    if _FASTER_WHISPER_MODEL is None:
        WhisperModel = _try_import_faster_whisper()
        if WhisperModel is None:
            return None
        log.info("Chargement du modèle faster-whisper '%s' (CPU int8)...", model_size)
        _FASTER_WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _FASTER_WHISPER_MODEL


def _decode_audio_pyav(source, sampling_rate: int = 16000) -> np.ndarray:
    """
    Décode WAV/MP3/OGG/FLAC/M4A vers un tableau NumPy float32 mono 16 kHz via PyAV.
    Évite le bogue `metadata_errors` de faster-whisper avec PyAV >= 19 et supprime
    la dépendance à un binaire ffmpeg externe.
    """
    import av

    resampler = av.AudioResampler(format="fltp", layout="mono", rate=sampling_rate)
    chunks = []
    try:
        with av.open(source, mode="r") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise InvalidAudioError("Aucune piste audio trouvée dans le fichier.")
            stream = audio_streams[0]
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            for resampled in resampler.resample(None):
                chunks.append(resampled.to_ndarray().reshape(-1))
    except InvalidAudioError:
        raise
    except Exception as exc:
        raise InvalidAudioError(f"Fichier audio invalide ou illisible : {exc}") from exc

    if not chunks:
        raise InvalidAudioError("Flux audio vide après décodage.")
    return np.concatenate(chunks).astype(np.float32)


def _infer_suffix(audio_bytes: bytes, filename: Optional[str]) -> str:
    if filename:
        ext = Path(filename).suffix.lower()
        if ext:
            return ext
    if audio_bytes.startswith(b"RIFF"):
        return ".wav"
    if audio_bytes.startswith(b"ID3") or audio_bytes[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return ".mp3"
    if audio_bytes.startswith(b"OggS"):
        return ".ogg"
    if audio_bytes.startswith(b"fLaC"):
        return ".flac"
    return ".wav"


def transcribe_audio(audio_input, filename: Optional[str] = None, model_size: str = "base") -> str:
    """
    Transcrit un fichier audio (.wav, .mp3, etc.) en texte français.

    Paramètres
    ----------
    audio_input : bytes | bytearray | str | Path
        Contenu binaire audio ou chemin vers le fichier.
    filename : str | None
        Nom original du fichier (utile si audio_input est en mémoire).
    model_size : str
        Taille du modèle Whisper ('tiny', 'base', 'small').
    """
    if not isinstance(audio_input, (bytes, bytearray, str, Path)):
        raise TypeError(f"Type audio_input non supporté : {type(audio_input)}")

    # 1) Voie privilégiée : faster-whisper + décodage PyAV
    fw_model = _get_faster_whisper_model(model_size=model_size)
    if fw_model is not None:
        source = io.BytesIO(audio_input) if isinstance(audio_input, (bytes, bytearray)) else str(audio_input)
        audio_array = _decode_audio_pyav(source)
        segments, _ = fw_model.transcribe(audio_array, language="fr", beam_size=5)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        log.info("ASR (faster-whisper) : %d caractères transcrits", len(text))
        return text

    # 2) Voie de repli : openai-whisper
    ow_module = _try_import_openai_whisper()
    if ow_module is not None:
        global _OPENAI_WHISPER_MODEL
        if _OPENAI_WHISPER_MODEL is None:
            _OPENAI_WHISPER_MODEL = ow_module.load_model(model_size)

        cleanup = False
        if isinstance(audio_input, (bytes, bytearray)):
            suffix = _infer_suffix(bytes(audio_input), filename)
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_input)
                source_path = tmp.name
            cleanup = True
        else:
            source_path = str(audio_input)

        try:
            result = _OPENAI_WHISPER_MODEL.transcribe(source_path, language="fr", fp16=False)
            text = result.get("text", "").strip()
            log.info("ASR (openai-whisper) : %d caractères transcrits", len(text))
            return text
        except Exception as exc:
            raise InvalidAudioError(f"Erreur de transcription audio : {exc}") from exc
        finally:
            if cleanup:
                try:
                    os.unlink(source_path)
                except OSError:
                    pass

    log.warning(
        "Aucun moteur ASR installé (faster-whisper ou openai-whisper requis)."
    )
    return "[ASR non disponible — veuillez installer faster-whisper ou openai-whisper]"


def process_audio_and_predict(audio_input, filename: Optional[str] = None) -> dict:
    """
    Pipeline complet Étape 2 (Module Audio) :
    Audio -> Transcription ASR -> Modèle de sentiment textuel.
    """
    from src.predict import predictor

    transcribed_text = transcribe_audio(audio_input, filename=filename)
    if not transcribed_text.strip():
        raise ValueError("Aucun texte transcrit depuis l'audio.")
    result = predictor.predict(transcribed_text)
    return {
        "source": "audio",
        "texte_extrait": transcribed_text,
        "sentiment_predit": result.sentiment_predit,
        "confiance": result.confiance,
    }
