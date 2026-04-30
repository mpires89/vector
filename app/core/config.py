from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "Image Vectorizer Service"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "A service that vectorizes images using CLIP embeddings "
        "to enable LLM-based recognition and RAG pipelines."
    )

    # CLIP model - options: openai/clip-vit-base-patch32, openai/clip-vit-large-patch14
    CLIP_MODEL: str = "openai/clip-vit-base-patch32"

    # ChromaDB settings
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "image_vectors"

    # Upload settings
    MAX_IMAGE_SIZE_MB: int = 10
    ALLOWED_IMAGE_TYPES: list[str] = ["image/jpeg", "image/png", "image/webp", "image/gif"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
