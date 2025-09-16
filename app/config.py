from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    SERPAPI_KEY: str | None = None
    MAX_PDF_UPLOAD_MB: int = 10
    STORAGE_DIR: str = "./data"
    LOG_FILE: str = "./logs/logs.json"
    RAG_INDEX_DIR: str = "./data/rag_index"

    class Config:
        env_file = ".env"

settings = Settings()
