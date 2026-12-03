import logging

from fastapi import APIRouter, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from controllers.EmbeddingController import EmbeddingController
from models.ChunkModel import ChunkModel
from models.ProjectModel import ProjectModel
from models.db_schemes import DataChunk
from routes.schemes.base import ResetRequest

logger = logging.getLogger("uvicorn.error")

embedder_router = APIRouter(
    prefix="/api/v1/embed",
    tags=["api_v1", "embeddings"],
)


@embedder_router.post("/index/{project_id}")
async def index_project(
    request: Request, project_id: str, body: ResetRequest = ResetRequest()
):
    """Embed every chunk of the project and store the vectors for semantic search."""
    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    project = await project_model.get_project_or_create_one(project_id=project_id)

    chunk_model = await ChunkModel.create_instance(db_client=request.app.db_client)
    controller = EmbeddingController(
        embedding_client=request.app.embedding_client,
        vectordb_client=request.app.vectordb_client,
    )

    indexed, page_size = 0, 100
    cursor = chunk_model.collection.find({"chunk_project_id": project.id}).sort(
        "chunk_order", 1
    )
    batch, first = [], True
    async for doc in cursor:
        batch.append(DataChunk(**doc))
        if len(batch) == page_size:
            indexed += await run_in_threadpool(
                controller.index_chunks, project_id, batch, body.do_reset and first
            )
            first, batch = False, []
    if batch:
        indexed += await run_in_threadpool(
            controller.index_chunks, project_id, batch, body.do_reset and first
        )

    if indexed == 0:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": "no_chunks_indexed"},
        )
    return JSONResponse(content={"signal": "index_success", "indexed": indexed})
