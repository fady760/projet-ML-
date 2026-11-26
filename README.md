# Classifieur de Sentiment Multi-source (*E-commerce Customer Voice*)

Système unifié de classification de sentiment (**positif**, **négatif**, **neutre**) sur des avis clients e-commerce provenant de trois modalités hétérogènes (**Texte**, **Image**, **Audio**), basé sur une **architecture en cascade** convergée vers un classifieur textuel unique et exposée via une **API REST FastAPI** et une **interface web Streamlit**.

---

## 1. Architecture Technique en Cascade

```
  Texte  ──► POST /predict/text  ───────────────────────────────────────┐
                                                                        │
  Image  ──► POST /predict/image ──► OCR (Pillow + pytesseract) ────────┼──► Classifieur Texte ──► Réponse JSON Unifiée
                                                                        │    (TF-IDF + Lexique)    {source, texte_extrait,
  Audio  ──► POST /predict/audio ──► ASR (Whisper / PyAV) ──────────────┤                           sentiment_predit,
                                                                        │                           confiance}
  Auto   ──► POST /predict       ──► Détection JSON / MIME / Extension ─┘
```

### Structure du dépôt

```text
ML project/
├── main.py                        # Point d'entrée racine (uvicorn main:app --reload)
├── app.py                         # Mini-application web de test (Streamlit)
├── requirements.txt               # Dépendances Python
├── README.md                      # Documentation technique
├── dataset_sentiment_ecommerce/   # Jeu de données de référence (textes.csv, images/, audios/)
├── models/                        # Artefacts sérialisés (.pkl)
│   ├── model.pkl                  # Pipeline complet (FeatureUnion + LogisticRegression)
│   ├── vectorizer.pkl             # Extracteur hybride entraîné
│   └── label_encoder.pkl          # Encodeur des classes (negatif, neutre, positif)
├── reports/                       # Rapports et visualisations générés par train.py
│   ├── evaluation_report.json     # Métriques détaillées (CV + OCR + ASR)
│   ├── confusion_matrix.png       # Matrices de confusion (Texte, OCR réel, ASR réel)
│   └── model_comparison.png       # Comparaison Baseline TF-IDF vs Pipeline Hybride
├── docs/
│   └── screenshots/               # Captures d'écran Swagger UI & Streamlit
├── src/
│   ├── __init__.py
│   ├── features.py                # Normalisation FR + FrenchSentimentFeatures
│   ├── train.py                   # Entraînement, sélection, évaluation et persistance
│   ├── predict.py                 # Prédicteur singleton unifié
│   ├── ocr_pipeline.py            # Module OCR (Pillow + pytesseract)
│   ├── asr_pipeline.py            # Module ASR (faster-whisper + PyAV / openai-whisper)
│   ├── schemas.py                 # Validation Pydantic (requêtes, fichiers MIME/taille, réponses)
│   └── main.py                    # Application FastAPI modulaire
└── tests/
    └── test_api.py                # Tests unitaires et d'intégration (pytest + TestClient/httpx)
```

---

## 2. Choix Techniques et Réalisation par Étape

### Étape 1 — Modélisation Texte ([src/features.py](src/features.py), [src/train.py](src/train.py))
- **Jeu d'entraînement** : `dataset_sentiment_ecommerce/textes.csv` (24 avis équilibrés : 8 `positif`, 8 `negatif`, 8 `neutre`).
- **Limitation d'une baseline TF-IDF pure sur 24 phrases** : sur un corpus aussi compact, les mots hors-vocabulaire (ex. *« je deteste ce produit »*) sont absents du dictionnaire TF-IDF, ce qui conduit à une exactitude CV 4-fold de `33.33 %` et à `40.00 %` en généralisation hors-corpus. De plus, la suppression naïve des stop-words français détruit les négations (`ne`, `pas`, `plus`, `aucun`), essentielles pour le sentiment.
- **Pipeline hybride sémantique retenu (`Hybride Sémantique + LogisticRegression`)** :
  1. **Embeddings sémantiques & Transformer Sentiment (ONNX Runtime)** :
     - `MiniLMEmbeddingTransformer` (`Xenova/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions, ONNX int8) pour généraliser sémantiquement à tout vocabulaire français hors-corpus sans dépendance PyTorch.
     - `MultilingualSentimentTransformer` (`Xenova/distilbert-base-multilingual-cased-sentiments-student`, 3 scores de polarité, ONNX int8).
  2. **Prétraitement linguistique & TF-IDF multi-échelle** : passage en minuscules, normalisation des diacritiques Unicode (absorbant les légères erreurs d'accents OCR, ex. `trés` → `tres`), conversion des symboles (`★`, `10/10`, `5/5`), préservation des négations/intensifieurs, `TfidfVectorizer` mots `(1, 2)` et caractères `char_wb (3, 5)`.
  3. **Descripteurs lexicaux & portée de négation (`FrenchSentimentFeatures`)** : gestion locale de portée de négation (ex. *« ne recommande pas »*, *« pas satisfait »* basculent vers la polarité négative ; *« bon de commande »* reste neutre ; *« aucun remboursement »* reste négatif).
  4. **Classification & sérialisation** : entraînement `LogisticRegression` dans un `Pipeline` / `FeatureUnion` scikit-learn sur `textes.csv` et sauvegarde de `models/model.pkl`, `models/vectorizer.pkl` et `models/label_encoder.pkl`.

### Étape 2 — Pipelines Multimodaux OCR & ASR ([src/ocr_pipeline.py](src/ocr_pipeline.py), [src/asr_pipeline.py](src/asr_pipeline.py))
- **Module Image (OCR)** : prétraitement avec `Pillow` (orientation EXIF, conversion RGB, mise à l'échelle si largeur < 600 px) puis extraction via `pytesseract` (`--oem 3 --psm 6`, packs `fra+eng`), avec détection automatique de `tesseract.exe` / `TESSDATA_PREFIX` et nettoyage de l'en-tête synthétique éventuel (`CAPTURE AVIS CLIENT`).
- **Module Audio (ASR)** : transcription en français via `faster-whisper` (`base`, CPU `int8`) avec décodage audio en mémoire par `PyAV` (compatible `.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a` sans nécessiter d'installation système de `ffmpeg`), et repli sur `openai-whisper` si présent.

### Étape 3 — API REST FastAPI & Validation Pydantic ([src/schemas.py](src/schemas.py), [src/main.py](src/main.py))
- Validation stricte via `TextRequest` (non vide, longueur 1–5000) et `FileUploadMetadata` (taille > 0 et ≤ 10 Mo, types MIME autorisés, cohérence d'extension).
- Gestion propre des erreurs HTTP **422 Unprocessable Entity** sur fichiers vides, corrompus (`InvalidImageError` / `InvalidAudioError`), trop volumineux, MIME non autorisés ou texte vide après extraction.
- Route unifiée `POST /predict` détectant automatiquement `application/json`, `multipart/form-data` (champ `file` ou `texte`) et `application/x-www-form-urlencoded`.

---

## 3. Résultats d'Évaluation

### Comparaison des modèles sur `textes.csv` (24 avis) et hors-corpus (15 avis)

| Modèle | CV 4-fold | Leave-One-Out | Hors-corpus (15 avis) |
| --- | :---: | :---: | :---: |
| Baseline TF-IDF + LogisticRegression | 33.33 % | 16.67 % | 40.00 % |
| Baseline TF-IDF + LinearSVC | 33.33 % | 25.00 % | 40.00 % |
| TF-IDF + Lexique FR + LR | 100.00 % | 100.00 % | 93.33 % |
| Embeddings MiniLM + LR | 70.83 % | 79.17 % | 100.00 % |
| **Hybride Sémantique + LR** *(retenu)* | **100.00 %** | **100.00 %** | **100.00 %** |
| Hybride Sémantique + CalibratedSVC | 100.00 % | 100.00 % | 100.00 % |

### Évaluation bout-en-bout sur les modalités Image, Audio et Généralisation

| Jeu de test | Taille | Exactitude (texte référence) | Exactitude (pipeline réel) | WER |
| --- | :---: | :---: | :---: | :---: |
| `images.csv` + `images/` (Tesseract `fra+eng`) | 9 PNG | 100.00 % (9/9) | **100.00 % (9/9)** | 0.0563 |
| `audios.csv` + `audios/` (Whisper `base`) | 9 MP3 | 100.00 % (9/9) | **100.00 % (9/9)** | 0.1368 |
| Sondes hors-corpus (dont *« je deteste ce produit »*) | 15 textes | — | **100.00 % (15/15)** | — |

![Comparaison des modèles](reports/model_comparison.png)

![Matrices de confusion multimodales](reports/confusion_matrix.png)

---

## 4. Installation et Lancement

### Prérequis système
1. **Python 3.10+** (testé sous Python 3.14.2)
2. **Tesseract-OCR** (avec les données `fra` et `eng`) pour le module OCR :
   ```powershell
   scoop install tesseract
   ```
   *(Ajouter `fra.traineddata` et `eng.traineddata` dans le dossier `tessdata` si non inclus.)*

### Installation des dépendances Python

```bash
pip install -r requirements.txt
```

### 1) Entraîner le modèle et générer les rapports

```bash
python src/train.py
```

### 2) Lancer l'API REST FastAPI

```bash
uvicorn main:app --reload
```

L'API est accessible sur `http://127.0.0.1:8000` :
- Documentation interactive Swagger : `http://127.0.0.1:8000/docs`
- Documentation ReDoc : `http://127.0.0.1:8000/redoc`
- Health Check : `GET http://127.0.0.1:8000/health`

### 3) Lancer la mini-application web Streamlit

Dans un second terminal :

```bash
streamlit run app.py
```

Accessible sur `http://127.0.0.1:8501`.

### 4) Exécuter les tests automatisés

```bash
pytest tests/test_api.py -v --cov=src
```

*(Dernier passage : **55 tests réussis sur 55** en 11.25 s, incluant les tests unitaires, la généralisation hors-corpus, les cas d'erreur `422` et les tests bout-en-bout sur images et audio réels du dataset.)*

---

## 5. Exemples d'appels API (`curl`)

```bash
# Texte
curl -X POST "http://127.0.0.1:8000/predict/text" \
  -H "Content-Type: application/json" \
  -d "{\"texte\": \"Produit conforme à la description, livraison super rapide !\"}"

# Image (OCR)
curl -X POST "http://127.0.0.1:8000/predict/image" \
  -F "file=@dataset_sentiment_ecommerce/images/I01.png"

# Audio (ASR)
curl -X POST "http://127.0.0.1:8000/predict/audio" \
  -F "file=@dataset_sentiment_ecommerce/audios/A01.mp3"

# Détection automatique
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@dataset_sentiment_ecommerce/images/I02.png"
```

---

## 6. Captures d'écran

### Documentation interactive Swagger (`/docs`)
![Swagger UI](docs/screenshots/swagger_docs.png)

### Mini-application web Streamlit — Analyse Texte
![Streamlit Texte](docs/screenshots/streamlit_app.png)

### Mini-application web Streamlit — Analyse Image (OCR)
![Streamlit Image OCR](docs/screenshots/streamlit_ocr.png)
