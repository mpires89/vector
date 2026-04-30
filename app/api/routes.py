import json
import logging
from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile, HTTPException, Request, Query

from app.core.config import settings
from app.api.schemas import (
    StoreImageResponse,
    SearchResponse,
    SearchResult,
    TextQueryRequest,
    ListResponse,
    DeleteResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def get_vectorizer(request: Request):
    return request.app.state.vectorizer


def _validate_image(file: UploadFile):
    if not file or not file.filename:
        raise HTTPException(status_code=422, detail="Nenhum arquivo foi enviado.")
    if file.content_type not in settings.ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Tipo de arquivo '{file.content_type}' não suportado. "
                f"Tipos aceitos: {', '.join(settings.ALLOWED_IMAGE_TYPES)}"
            ),
        )


def _validate_size(image_bytes: bytes):
    max_bytes = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Imagem muito grande. Tamanho máximo: {settings.MAX_IMAGE_SIZE_MB} MB.",
        )


@router.post("/images", response_model=StoreImageResponse, tags=["Ingest"])
async def store_image(
    request: Request,
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(None),
    image_id: Optional[str] = Form(None),
):
    _validate_image(file)
    image_bytes = await file.read()
    _validate_size(image_bytes)

    parsed_metadata: dict = {}
    if metadata:
        try:
            parsed_metadata = json.loads(metadata)
            if not isinstance(parsed_metadata, dict):
                raise HTTPException(status_code=422, detail="O campo 'metadata' deve ser um objeto JSON.")
        except json.JSONDecodeError:
            raise HTTPException(status_code=422, detail="O campo 'metadata' contém JSON inválido.")

    parsed_metadata.setdefault("filename", file.filename)
    parsed_metadata.setdefault("content_type", file.content_type)

    try:
        vectorizer = get_vectorizer(request)
        result = vectorizer.store_image(image_bytes, parsed_metadata, image_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Erro ao vetorizar imagem")
        raise HTTPException(status_code=422, detail=f"Não foi possível processar a imagem: {exc}")

    return result


@router.post("/search/image", response_model=SearchResponse, tags=["Search"])
async def search_by_image(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=50),
):
    _validate_image(file)
    image_bytes = await file.read()
    _validate_size(image_bytes)

    try:
        vectorizer = get_vectorizer(request)
        raw = vectorizer.search_similar(image_bytes, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Erro na busca por imagem")
        raise HTTPException(status_code=422, detail=f"Não foi possível processar a busca: {exc}")

    return SearchResponse(query_type="image", results=[SearchResult(**r) for r in raw])


@router.post("/search/text", response_model=SearchResponse, tags=["Search"])
async def search_by_text(
    request: Request,
    body: TextQueryRequest,
):
    if not body.query or not body.query.strip():
        raise HTTPException(status_code=422, detail="O campo 'query' é obrigatório e não pode ser vazio.")

    try:
        vectorizer = get_vectorizer(request)
        raw = vectorizer.search_by_text(body.query, top_k=body.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Erro na busca por texto")
        raise HTTPException(status_code=422, detail=f"Não foi possível processar a busca: {exc}")

    return SearchResponse(query_type="text", results=[SearchResult(**r) for r in raw])


@router.get("/images", response_model=ListResponse, tags=["Management"])
async def list_images(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    try:
        vectorizer = get_vectorizer(request)
        return vectorizer.list_images(limit=limit, offset=offset)
    except Exception as exc:
        logger.exception("Erro ao listar imagens")
        raise HTTPException(status_code=422, detail=f"Não foi possível listar as imagens: {exc}")


@router.delete("/images/{image_id}", response_model=DeleteResponse, tags=["Management"])
async def delete_image(image_id: str, request: Request):
    if not image_id or not image_id.strip():
        raise HTTPException(status_code=422, detail="O parâmetro 'image_id' é obrigatório.")

    try:
        vectorizer = get_vectorizer(request)
        vectorizer.delete_image(image_id)
    except Exception as exc:
        logger.exception("Erro ao deletar imagem")
        raise HTTPException(status_code=422, detail=f"Não foi possível remover a imagem: {exc}")

    return DeleteResponse(success=True, deleted_id=image_id)
