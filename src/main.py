from contextlib import asynccontextmanager

from fastapi import FastAPI
from helpers.config import get_settings
from routes import base, data, ChunkEmbedder, search, generation
from motor.motor_asyncio import AsyncIOMotorClient
from stores.llm.LLMFactory import LLMFactory
from stores.vectordb.VectorDBPFactory import VectorDBPFactory


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    app.mongo_conn = AsyncIOMotorClient(settings.MONGODB_URI)
    app.db_client = app.mongo_conn[settings.MONGODB_NAME]

    llm_factory = LLMFactory(config=settings)
    vectordb_provider_factory = VectorDBPFactory(settings)

    generation_backend = settings.GENERATION_BACKEND
    embedding_backend = settings.EMBEDDING_BACKEND

    # Create generation client
    if generation_backend == embedding_backend:
        app.generation_client = llm_factory.create(provider=generation_backend)
        app.embedding_client = app.generation_client
    else:
        app.generation_client = llm_factory.create(provider=generation_backend)
        app.embedding_client = llm_factory.create(provider=embedding_backend)

    app.generation_client.set_generation_model(model_id=settings.GENERATION_MODEL_ID)

    app.embedding_client.set_embedding_model(
        model_id=settings.EMBEDDING_MODEL_ID,
        embedding_size=settings.EMBEDDING_MODEL_SIZE,
    )

    # vector db client
    app.vectordb_client = vectordb_provider_factory.create(
        provider=settings.VECTOR_DB_BACKEND
    )

    app.vectordb_client.connect()

    try:
        yield
    finally:
        app.mongo_conn.close()


app = FastAPI(lifespan=lifespan)

# Register API routers
app.include_router(base.base_router)
app.include_router(data.data_router)
app.include_router(ChunkEmbedder.embedder_router)
app.include_router(search.search_router)
app.include_router(generation.generation_router)
