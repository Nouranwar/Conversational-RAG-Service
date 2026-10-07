from contextlib import asynccontextmanager

from fastapi import FastAPI
from helpers.config import get_settings
from routes import base, data
from motor.motor_asyncio import AsyncIOMotorClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    app.mongo_conn = AsyncIOMotorClient(settings.MONGODB_URI)

    app.db_client = app.mongo_conn[settings.MONGODB_NAME]

    yield

    app.mongo_conn.close()


app = FastAPI(lifespan=lifespan)


app.include_router(base.base_router)
app.include_router(data.data_router)
