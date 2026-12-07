import logging

from fastapi import APIRouter, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from controllers.GenerationController import GenerationController
from models import ResponseSignal
from routes.schemes.search import SearchRequest

logger = logging.getLogger(__name__)

generation_router = APIRouter(
    prefix="/api/v1/generation",
    tags=["api_v1", "generation"],
)


@generation_router.post("/answer/{project_id}")
async def answer_question(request: Request, project_id: str, body: SearchRequest):
    """Answer a question from the project's indexed documents."""
    controller = GenerationController(
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        vectordb_client=request.app.vectordb_client,
    )
    answer, chunks = await run_in_threadpool(
        controller.answer, project_id, body.text, body.limit
    )

    if chunks is None:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.PROJECT_INDEXING_FAILED.value},
        )
    if not answer:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.GENERATION_FAILED.value},
        )

    return JSONResponse(
        content={
            "signal": ResponseSignal.GENERATION_SUCCESS.value,
            "answer": answer,
            "sources": controller.format_sources(chunks),
        }
    )
