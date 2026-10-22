from contextlib import asynccontextmanager

from fastapi import FastAPI
from helpers.config import get_settings
from routes import base, data
from motor.motor_asyncio import AsyncIOMotorClient
from stores.llm.LLMFactory import LLMFactory


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    app.mongo_conn = AsyncIOMotorClient(settings.MONGODB_URI)
    app.db_client = app.mongo_conn[settings.MONGODB_NAME]

    app.llm_factory = LLMFactory(config=settings)

    generation_backend = settings.GENERATION_BACKEND
    embedding_backend = settings.EMBEDDING_BACKEND

    if generation_backend == embedding_backend:
        generation_client = app.llm_factory.create(provider=generation_backend)
        embedding_client = generation_client
    else:
        generation_client = app.llm_factory.create(provider=generation_backend)
        embedding_client = app.llm_factory.create(provider=embedding_backend)

    generation_client.set_generation_model(model_id=settings.GENERATION_MODEL_ID)

    embedding_client.set_embedding_model(
        model_id=settings.EMBEDDING_MODEL_ID,
        embedding_size=settings.EMBEDDING_MODEL_SIZE,
    )

    app.generation_client = generation_client
    app.embedding_client = embedding_client

    try:
        yield
    finally:
        app.mongo_conn.close()


app = FastAPI(lifespan=lifespan)


app.include_router(base.base_router)
app.include_router(data.data_router)
