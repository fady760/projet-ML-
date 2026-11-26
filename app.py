"""
Étape 4 (Option B) — Mini-application web Streamlit pour tester l'API Multi-source.
"""

from pathlib import Path
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"
DATASET_DIR = Path(__file__).resolve().parent / "dataset_sentiment_ecommerce"

st.set_page_config(
    page_title="Classifieur de Sentiment — E-commerce",
    page_icon="🛍️",
    layout="centered",
)

st.markdown("""
<style>
    .sentiment-card {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        margin: 0.75rem 0;
        border-left: 6px solid;
    }
    .positif { background: #ecfdf5; border-color: #10b981; color: #065f46; }
    .negatif { background: #fef2f2; border-color: #ef4444; color: #7f1d1d; }
    .neutre  { background: #eff6ff; border-color: #3b82f6; color: #1e3a8a; }
    .badge-title { font-size: 1.35rem; font-weight: 700; margin-bottom: 0.25rem; }
    .badge-sub { font-size: 0.95rem; opacity: 0.9; }
</style>
""", unsafe_allow_html=True)

st.title("🛍️ Classifieur de Sentiment Multi-source")
st.markdown(
    "Analysez des avis clients **e-commerce** depuis du texte brut, une capture d'écran "
    "(**OCR**) ou un enregistrement vocal (**ASR**) via une architecture en cascade."
)

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("⚙️ Configuration API")
    api_url = st.text_input("URL de l'API FastAPI", value=API_BASE)
    if st.button("🔍 Vérifier la connexion"):
        try:
            r = requests.get(f"{api_url}/health", timeout=5)
            if r.status_code == 200:
                data = r.json()
                st.success(
                    f"✅ API en ligne (v{data.get('version')}) | "
                    f"Modèle: {'OK' if data.get('model_loaded') else 'NOK'} | "
                    f"OCR: {'OK' if data.get('ocr_available') else 'NOK'} | "
                    f"ASR: {'OK' if data.get('asr_available') else 'NOK'}"
                )
            else:
                st.error(f"❌ Statut HTTP {r.status_code}")
        except Exception as exc:
            st.error(f"❌ Connexion impossible : {exc}")

    st.markdown("---")
    st.markdown(f"**[📖 Documentation Swagger]({api_url}/docs)**")
    st.markdown(f"**[📄 Documentation ReDoc]({api_url}/redoc)**")

    if st.session_state.history:
        st.markdown("---")
        st.subheader("🕒 Historique récent")
        for item in reversed(st.session_state.history[-5:]):
            st.caption(
                f"[{item['source']}] **{item['sentiment_predit']}** "
                f"({item['confiance']:.0%}) — {item['texte_extrait'][:45]}..."
            )

mode = st.radio(
    "Choisissez la modalité d'entrée :",
    options=["📝 Texte", "🖼️ Image (OCR)", "🎙️ Audio (ASR)", "✨ Auto-détection (/predict)"],
    horizontal=True,
)

result = None
error_msg = None

# ─── 1. Texte ─────────────────────────────────────────────────────────────────
if mode == "📝 Texte":
    st.subheader("Saisir un avis client")
    presets = {
        "-- Saisie libre --": "",
        "Exemple Positif": "Produit conforme à la description, livraison super rapide en 24h, je recommande vivement !",
        "Exemple Négatif": "Article reçu cassé et le service client ne répond pas depuis une semaine. Très déçu.",
        "Exemple Neutre": "Le colis est arrivé dans les délais annoncés. L'emballage est standard.",
    }
    choice = st.selectbox("Charger un exemple rapide :", list(presets.keys()))
    user_text = st.text_area(
        "Texte de l'avis",
        value=presets[choice],
        placeholder="Ex : Produit conforme à la description, livraison super rapide !",
        height=120,
    )
    if st.button("🔮 Analyser le sentiment", type="primary"):
        if not user_text.strip():
            st.warning("Veuillez saisir un texte avant d'analyser.")
        else:
            with st.spinner("Analyse du texte en cours…"):
                try:
                    r = requests.post(f"{api_url}/predict/text", json={"texte": user_text}, timeout=15)
                    if r.status_code == 200:
                        result = r.json()
                    else:
                        error_msg = r.json().get("detail", r.text)
                except Exception as exc:
                    error_msg = str(exc)

# ─── 2. Image ─────────────────────────────────────────────────────────────────
elif mode == "🖼️ Image (OCR)":
    st.subheader("Importer une capture d'écran d'avis")
    st.caption("Formats acceptés : PNG, JPEG, BMP, TIFF, WebP")

    sample_imgs = sorted((DATASET_DIR / "images").glob("*.png")) if (DATASET_DIR / "images").exists() else []
    img_source = st.radio("Source de l'image :", ["Téléverser un fichier", "Exemple du dataset"], horizontal=True)

    img_bytes, img_name, img_mime = None, None, "image/png"
    if img_source == "Téléverser un fichier":
        uploaded_img = st.file_uploader("Sélectionner une image", type=["png", "jpg", "jpeg", "bmp", "tiff", "webp"])
        if uploaded_img:
            img_bytes = uploaded_img.getvalue()
            img_name = uploaded_img.name
            img_mime = uploaded_img.type or "image/png"
    elif sample_imgs:
        selected_path = st.selectbox("Choisir une capture :", sample_imgs, format_func=lambda p: p.name)
        if selected_path:
            img_bytes = selected_path.read_bytes()
            img_name = selected_path.name
            img_mime = "image/png"

    if img_bytes:
        st.image(img_bytes, caption=f"Aperçu : {img_name}", width="stretch")

    if st.button("🔮 Extraire (OCR) et analyser", type="primary"):
        if not img_bytes:
            st.warning("Veuillez sélectionner ou importer une image.")
        else:
            with st.spinner("Extraction OCR (pytesseract) et classification…"):
                try:
                    r = requests.post(
                        f"{api_url}/predict/image",
                        files={"file": (img_name, img_bytes, img_mime)},
                        timeout=30,
                    )
                    if r.status_code == 200:
                        result = r.json()
                    else:
                        error_msg = r.json().get("detail", r.text)
                except Exception as exc:
                    error_msg = str(exc)

# ─── 3. Audio ─────────────────────────────────────────────────────────────────
elif mode == "🎙️ Audio (ASR)":
    st.subheader("Importer un avis vocal")
    st.caption("Formats acceptés : WAV, MP3, OGG, FLAC, M4A")

    sample_auds = sorted((DATASET_DIR / "audios").glob("*.*")) if (DATASET_DIR / "audios").exists() else []
    aud_source = st.radio("Source audio :", ["Téléverser un fichier", "Exemple du dataset"], horizontal=True)

    aud_bytes, aud_name, aud_mime = None, None, "audio/mpeg"
    if aud_source == "Téléverser un fichier":
        uploaded_aud = st.file_uploader("Sélectionner un fichier audio", type=["wav", "mp3", "ogg", "flac", "m4a"])
        if uploaded_aud:
            aud_bytes = uploaded_aud.getvalue()
            aud_name = uploaded_aud.name
            aud_mime = uploaded_aud.type or "audio/wav"
    elif sample_auds:
        selected_aud = st.selectbox("Choisir un audio :", sample_auds, format_func=lambda p: p.name)
        if selected_aud:
            aud_bytes = selected_aud.read_bytes()
            aud_name = selected_aud.name
            aud_mime = "audio/wav" if selected_aud.suffix.lower() == ".wav" else "audio/mpeg"

    if aud_bytes:
        st.audio(aud_bytes)

    if st.button("🔮 Transcrire (ASR) et analyser", type="primary"):
        if not aud_bytes:
            st.warning("Veuillez sélectionner ou importer un fichier audio.")
        else:
            with st.spinner("Transcription ASR (Whisper) et classification…"):
                try:
                    r = requests.post(
                        f"{api_url}/predict/audio",
                        files={"file": (aud_name, aud_bytes, aud_mime)},
                        timeout=120,
                    )
                    if r.status_code == 200:
                        result = r.json()
                    else:
                        error_msg = r.json().get("detail", r.text)
                except Exception as exc:
                    error_msg = str(exc)

# ─── 4. Auto-détection (/predict) ─────────────────────────────────────────────
elif mode == "✨ Auto-détection (/predict)":
    st.subheader("Route unifiée POST /predict")
    st.caption("Envoyez soit un texte, soit un fichier (image ou audio) — l'API détecte la modalité automatiquement.")
    auto_text = st.text_input("Texte (optionnel si un fichier est fourni) :")
    auto_file = st.file_uploader("Ou fichier (image / audio) :", type=["png", "jpg", "jpeg", "wav", "mp3", "ogg", "flac"])
    if st.button("🚀 Envoyer à POST /predict", type="primary"):
        with st.spinner("Détection automatique et classification…"):
            try:
                if auto_file is not None:
                    r = requests.post(
                        f"{api_url}/predict",
                        files={"file": (auto_file.name, auto_file.getvalue(), auto_file.type)},
                        timeout=120,
                    )
                elif auto_text.strip():
                    r = requests.post(f"{api_url}/predict", json={"texte": auto_text}, timeout=15)
                else:
                    st.warning("Fournissez un texte ou un fichier.")
                    r = None
                if r is not None:
                    if r.status_code == 200:
                        result = r.json()
                    else:
                        error_msg = r.json().get("detail", r.text)
            except Exception as exc:
                error_msg = str(exc)

# ─── Affichage du résultat ────────────────────────────────────────────────────
if error_msg:
    st.error(f"**Erreur :** {error_msg}")

if result:
    st.session_state.history.append(result)
    st.markdown("---")
    st.subheader("📊 Résultat de l'analyse")

    sentiment = result.get("sentiment_predit", "neutre")
    confidence = float(result.get("confiance", 0.0))
    source = result.get("source", "text")
    texte_extrait = result.get("texte_extrait", "")

    emoji_map = {"positif": "😊", "negatif": "😡", "neutre": "😐"}
    label_map = {"positif": "Positif", "negatif": "Négatif", "neutre": "Neutre"}
    emoji = emoji_map.get(sentiment, "❓")
    label = label_map.get(sentiment, sentiment.capitalize())
    css_cls = sentiment if sentiment in ("positif", "negatif", "neutre") else "neutre"

    st.markdown(
        f"""
        <div class="sentiment-card {css_cls}">
            <div class="badge-title">{emoji} Sentiment prédit : {label}</div>
            <div class="badge-sub">Source détectée : <code>{source}</code> &bull; Confiance : <strong>{confidence:.1%}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(min(max(confidence, 0.0), 1.0), text=f"Indice de confiance du modèle : {confidence:.2%}")

    with st.expander("📄 Texte extrait / utilisé par le classifieur", expanded=True):
        st.write(texte_extrait)

    with st.expander("🔍 Réponse JSON complète de l'API"):
        st.json(result)
