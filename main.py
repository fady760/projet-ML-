"""
Point d'entrée racine pour lancer l'API avec : `uvicorn main:app --reload`.
Réexporte l'application FastAPI définie dans `src/main.py`.
"""

from src.main import app  # noqa: F401
