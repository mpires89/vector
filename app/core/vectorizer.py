import io
import uuid
import base64
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from transformers import CLIPProcessor, CLIPModel
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import settings


class ImageVectorizer:
    def __init__(self):
        print(f"  Loading CLIP model: {settings.CLIP_MODEL}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(settings.CLIP_MODEL).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(settings.CLIP_MODEL)
        print(f"  CLIP model loaded on device: {self.device}")

        print(f"  Connecting to ChromaDB at: {settings.CHROMA_PERSIST_DIR}")
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"  Collection '{settings.CHROMA_COLLECTION_NAME}' ready.")

    def _load_image(self, image_bytes: bytes) -> Image.Image:
        try:
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except UnidentifiedImageError:
            raise ValueError("O arquivo enviado não é uma imagem válida ou está corrompido.")

    def generate_embedding(self, image_bytes: bytes) -> list[float]:
        image = self._load_image(image_bytes)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            vision_outputs = self.model.vision_model(**inputs)
            image_embeds = self.model.visual_projection(vision_outputs.pooler_output)
            image_embeds = F.normalize(image_embeds, dim=-1)

        return image_embeds.squeeze().cpu().tolist()

    def store_image(
        self,
        image_bytes: bytes,
        metadata: dict,
        image_id: Optional[str] = None,
    ) -> dict:
        doc_id = image_id or str(uuid.uuid4())
        embedding = self.generate_embedding(image_bytes)

        thumb = self._make_thumbnail(image_bytes)
        metadata["thumbnail_b64"] = thumb
        metadata["image_id"] = doc_id

        self.collection.upsert(
            ids=[doc_id],
            embeddings=[embedding],
            metadatas=[metadata],
            documents=[metadata.get("filename", doc_id)],
        )

        return {"id": doc_id, "embedding_dim": len(embedding), "metadata": metadata}

    def search_similar(self, image_bytes: bytes, top_k: int = 5) -> list[dict]:
        embedding = self.generate_embedding(image_bytes)
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["metadatas", "documents", "distances"],
        )

        return [
            {
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "similarity": round(1 - results["distances"][0][i], 4),
                "metadata": results["metadatas"][0][i],
            }
            for i in range(len(results["ids"][0]))
        ]

    def search_by_text(self, text_query: str, top_k: int = 5) -> list[dict]:
        if not text_query or not text_query.strip():
            raise ValueError("O campo 'query' não pode ser vazio.")

        inputs = self.processor(
            text=[text_query], return_tensors="pt", padding=True
        ).to(self.device)

        with torch.no_grad():
            text_outputs = self.model.text_model(**inputs)
            text_embeds = self.model.text_projection(text_outputs.pooler_output)
            text_embeds = F.normalize(text_embeds, dim=-1)

        text_embedding = text_embeds.squeeze().cpu().tolist()

        results = self.collection.query(
            query_embeddings=[text_embedding],
            n_results=top_k,
            include=["metadatas", "documents", "distances"],
        )

        return [
            {
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "similarity": round(1 - results["distances"][0][i], 4),
                "metadata": results["metadatas"][0][i],
            }
            for i in range(len(results["ids"][0]))
        ]

    def delete_image(self, image_id: str) -> bool:
        self.collection.delete(ids=[image_id])
        return True

    def list_images(self, limit: int = 20, offset: int = 0) -> dict:
        result = self.collection.get(
            limit=limit,
            offset=offset,
            include=["metadatas", "documents"],
        )
        items = [
            {
                "id": result["ids"][i],
                "document": result["documents"][i],
                "metadata": result["metadatas"][i],
            }
            for i in range(len(result["ids"]))
        ]
        return {"total": self.collection.count(), "items": items}

    def _make_thumbnail(self, image_bytes: bytes, size: tuple = (128, 128)) -> str:
        img = self._load_image(image_bytes)
        img.thumbnail(size)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=70)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
