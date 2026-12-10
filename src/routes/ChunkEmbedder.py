import logging
import time

from fastapi import APIRouter, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from controllers.EmbeddingController import EmbeddingController
from models.ChunkModel import ChunkModel
from models.ProjectModel import ProjectModel
from models.db_schemes import DataChunk
from routes.schemes.base import ResetRequest

logger = logging.getLogger(__name__)

embedder_router = APIRouter(
    prefix="/api/v1/embed",
    tags=["api_v1", "embeddings"],
)


@embedder_router.post("/index/{project_id}")
async def index_project(
    request: Request, project_id: str, body: ResetRequest = ResetRequest()
):
    """Embed the project's chunks and store the vectors for semantic search.

    do_reset=false: keep the existing vectors and add the chunks that are not indexed yet.
    do_reset=true:  drop the project's vector collection and index every chunk again.
    """
    started = time.perf_counter()
    logger.info("Indexing project %s (do_reset=%s)", project_id, body.do_reset)

    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    project = await project_model.get_project_or_create_one(project_id=project_id)

    chunk_model = await ChunkModel.create_instance(db_client=request.app.db_client)
    controller = EmbeddingController(
        embedding_client=request.app.embedding_client,
        vectordb_client=request.app.vectordb_client,
    )

    if body.do_reset:
        # before reading any chunk: the old vectors must go even if the project has none left
        await run_in_threadpool(controller.reset_collection, project_id)

    # one page of chunks = one embedding request
    indexed, page_size = 0, controller.embedding_batch_size
    cursor = chunk_model.collection.find({"chunk_project_id": project.id}).sort(
        "chunk_order", 1
    )
    batch = []
    async for doc in cursor:
        batch.append(DataChunk(**doc))
        if len(batch) == page_size:
            indexed += await run_in_threadpool(
                controller.index_chunks, project_id, batch
            )
            batch = []
    if batch:
        indexed += await run_in_threadpool(controller.index_chunks, project_id, batch)

    if indexed == 0:
        logger.warning(
            "Indexing project %s stored nothing (no chunks yet: run /data/process; "
            "or the cause was logged above)",
            project_id,
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": "no_chunks_indexed"},
        )
    logger.info(
        "Indexing project %s done: %s chunks in %.1fs",
        project_id,
        indexed,
        time.perf_counter() - started,
    )
    return JSONResponse(content={"signal": "index_success", "indexed": indexed})
