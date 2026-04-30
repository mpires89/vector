# Image Vectorizer Service

Serviço que vetoriza imagens usando embeddings **CLIP** (OpenAI) e armazena os vetores no **ChromaDB**, expondo uma API REST para ingestão e busca semântica — ideal para pipelines de RAG e reconhecimento via LLMs.

---

## Arquitetura

```
┌──────────────────────────────────────────────────────────────────────┐
│                        Image Vectorizer Service                      │
│                                                                      │
│  ┌─────────────┐    ┌──────────────────┐    ┌────────────────────┐  │
│  │  FastAPI    │───▶│  CLIP Model      │───▶│  ChromaDB          │  │
│  │  REST API   │    │  (Transformers)  │    │  (Vector Store)    │  │
│  └─────────────┘    └──────────────────┘    └────────────────────┘  │
│         │                                             │              │
│         ▼                                             ▼              │
│  ┌─────────────┐                           ┌────────────────────┐  │
│  │  Upload /   │                           │  Cosine Similarity │  │
│  │  Query API  │                           │  Search (ANN)      │  │
│  └─────────────┘                           └────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

### Por que CLIP?

O [CLIP](https://openai.com/research/clip) (Contrastive Language–Image Pretraining) projeta **imagens e textos no mesmo espaço vetorial**. Isso significa que você pode:

- Buscar imagens com descrição em texto natural → *"nota fiscal com tabela de valores"*
- Encontrar imagens visualmente similares a uma imagem de consulta
- Usar os embeddings como contexto para um LLM em fluxos de RAG multimodal

---

## Estrutura do Projeto

```
vetor-converter/
├── app/
│   ├── main.py              # Entry point FastAPI
│   ├── core/
│   │   ├── config.py        # Configurações (pydantic-settings)
│   │   └── vectorizer.py    # CLIP + ChromaDB (lógica principal)
│   └── api/
│       ├── routes.py        # Endpoints REST
│       └── schemas.py       # Modelos Pydantic
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Início Rápido

### Opção 1 — Docker (recomendado)

```bash
docker compose up --build
```

O serviço ficará disponível em `http://localhost:8000`.

> **Nota:** Na primeira execução o modelo CLIP (~350 MB) será baixado automaticamente do Hugging Face.

### Opção 2 — Local com Poetry (recomendado para desenvolvimento)

```bash
# Instalar dependências de produção + dev
poetry install

# Opção A — rodar diretamente pelo Poetry (recomendado, sem precisar ativar o shell)
poetry run uvicorn app.main:app --reload

# Opção B — ativar o virtualenv no shell atual (Poetry 2.x)
eval $(poetry env activate)
uvicorn app.main:app --reload
```

Comandos úteis do dia a dia:

```bash
# Adicionar uma nova dependência
poetry add <pacote>

# Adicionar dependência apenas para dev
poetry add --group dev <pacote>

# Atualizar todas as dependências dentro das restrições de versão
poetry update

# Verificar vulnerabilidades / inconsistências
poetry check

# Rodar linter
poetry run ruff check app/

# Rodar testes
poetry run pytest
```

---

## API Reference

Documentação interativa disponível em:
- **Swagger UI** → `http://localhost:8000/docs`
- **Redoc** → `http://localhost:8000/redoc`

### Endpoints

| Método | Rota | Descrição |
|--------|------|-----------|
| `POST` | `/api/v1/images` | Vetoriza e armazena uma imagem |
| `POST` | `/api/v1/search/image` | Busca imagens similares por imagem |
| `POST` | `/api/v1/search/text` | Busca imagens por texto (RAG) |
| `GET` | `/api/v1/images` | Lista todas as imagens armazenadas |
| `DELETE` | `/api/v1/images/{id}` | Remove uma imagem do store |
| `GET` | `/health` | Health check |

---

## Exemplos de Uso

### 1. Armazenar uma imagem

```bash
curl -X POST http://localhost:8000/api/v1/images \
  -F "file=@foto.jpg" \
  -F 'metadata={"source":"scanner","description":"contrato assinado","tags":["juridico","contrato"]}'
```

Resposta:
```json
{
  "id": "b3f1a2d4-...",
  "embedding_dim": 512,
  "metadata": { "filename": "foto.jpg", "source": "scanner", ... }
}
```

### 2. Buscar por texto (RAG)

```bash
curl -X POST http://localhost:8000/api/v1/search/text \
  -H "Content-Type: application/json" \
  -d '{"query": "contrato com assinatura", "top_k": 3}'
```

Resposta:
```json
{
  "query_type": "text",
  "results": [
    { "id": "b3f1a2d4-...", "similarity": 0.87, "metadata": { ... } },
    ...
  ]
}
```

### 3. Buscar por imagem similar

```bash
curl -X POST "http://localhost:8000/api/v1/search/image?top_k=5" \
  -F "file=@query.png"
```

---

## Integração com LLMs (RAG Flow)

```
Usuário pergunta ao LLM sobre uma imagem
          │
          ▼
LLM chama POST /api/v1/search/text com a pergunta
          │
          ▼
Serviço retorna top-k imagens similares + metadados
          │
          ▼
LLM usa os metadados (descrição, tags, fonte) como contexto
          │
          ▼
LLM gera resposta fundamentada nas imagens relevantes
```

---

## Configuração

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `CLIP_MODEL` | `openai/clip-vit-base-patch32` | Modelo CLIP do Hugging Face |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Diretório de persistência do ChromaDB |
| `CHROMA_COLLECTION_NAME` | `image_vectors` | Nome da coleção no ChromaDB |
| `MAX_IMAGE_SIZE_MB` | `10` | Tamanho máximo de upload em MB |

Para usar o modelo maior (maior precisão, mais lento):
```
CLIP_MODEL=openai/clip-vit-large-patch14
```

---

## Tecnologias

- **[FastAPI](https://fastapi.tiangolo.com/)** — Framework web assíncrono
- **[CLIP](https://huggingface.co/openai/clip-vit-base-patch32)** — Embeddings multimodais (imagem + texto)
- **[ChromaDB](https://www.trychroma.com/)** — Vector database local com persistência
- **[Transformers](https://huggingface.co/docs/transformers)** — Carregamento do modelo CLIP
- **[Pillow](https://pillow.readthedocs.io/)** — Processamento de imagens
