import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Load .env from project root or backend directory
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BASE_DIR / ".env")


class Settings:
    APP_NAME: str = "EduAI"
    APP_VERSION: str = "2.0.0"
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "8000"))

    # Database (SQLite by default; supports PostgreSQL via DATABASE_URL)
    DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'eduai.db').as_posix()}")

    # Auth / Security
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "eduai-dev-secret-change-in-production-9f8a7b6c5d4e")
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_HOURS: int = int(os.getenv("JWT_EXPIRE_HOURS", "72"))

    # Storage paths
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    SAMPLE_DOCS_DIR: Path = BASE_DIR / "sample_docs"
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".pptx", ".txt", ".md")

    # AI Provider keys
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
    LLM_MODEL_OPENAI: str = os.getenv("LLM_MODEL_OPENAI", "gpt-4o-mini")
    LLM_MODEL_GEMINI: str = os.getenv("LLM_MODEL_GEMINI", "gemini-2.5-flash")
    EMBED_MODEL_OPENAI: str = os.getenv("EMBED_MODEL_OPENAI", "text-embedding-3-small")
    EMBED_MODEL_GEMINI: str = os.getenv("EMBED_MODEL_GEMINI", "text-embedding-004")

    # RAG settings
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "900"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "180"))
    LOCAL_EMBED_DIM: int = 384

    # CORS
    CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
        ).split(",")
        if origin.strip()
    ]


settings = Settings()
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
