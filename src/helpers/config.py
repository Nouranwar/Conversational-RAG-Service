from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    APP_NAME: str
    APP_VERSION: str

    FILE_ALLOWED_TYPES: list
    FILE_MAX_SIZE: int
    FILE_DEFAULT_CHUNK_SIZE: int

    MONGODB_URI: str
    MONGODB_NAME: str

    # ============ LLM Settings ============

    GENERATION_BACKEND: str
    EMBEDDING_BACKEND: str

    COHERE_API_KEY: str = None

    GENERATION_MODEL_ID: str = None
    EMBEDDING_MODEL_ID: str = None

    EMBEDDING_MODEL_SIZE: int = None

    # Token budgets, counted with the generation model's tokenizer.
    # Input = system prompt + question + retrieved chunks (see GenerationController).
    DEFAULT_INPUT_MAX_TOKENS: int = None
    DEFAULT_OUTPUT_MAX_TOKENS: int = None
    DEFAULT_TEMPERATURE: float = None

    # ==================== Chunking / Retrieval ====================

    # Recursive character text splitting, in characters
    # (FILE_DEFAULT_CHUNK_SIZE above is the upload read size in bytes, not this)
    TEXT_CHUNK_SIZE: int = 800
    TEXT_CHUNK_OVERLAP: int = 150

    # Chunks retrieved when a request does not send `limit`
    RETRIEVAL_TOP_K: int = 5
    # Characters of each retrieved chunk shown in the `sources` of an answer
    SOURCE_SNIPPET_LENGTH: int = 200

    # ==================== Logging ====================

    # DEBUG, INFO, WARNING or ERROR: level of this project's own logs
    LOG_LEVEL: str = "INFO"

    # ==================== Vector DB Config ====================

    VECTOR_DB_BACKEND: str
    VECTOR_DB_PATH: str
    VECTOR_DB_DISTANCE_METHOD: str | None = None

    class Config:
        env_file = ".env"


def get_settings():
    return Settings()
