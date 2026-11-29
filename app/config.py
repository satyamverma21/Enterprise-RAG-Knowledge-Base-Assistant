import os

from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "document_chunks")
JWT_SECRET = os.getenv("JWT_SECRET", "change-me-in-production")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
DATABASE_PATH = os.getenv("DATABASE_PATH", "data/app.db")
DATABASE_URL = os.getenv("DATABASE_URL", "")
