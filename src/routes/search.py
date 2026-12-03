import logging

from fastapi import APIRouter, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from controllers.SearchController import SearchController
from routes.schemes.search import SearchRequest
from models import ResponseSignal


logger = logging.getLogger("uvicorn.error")

search_router = APIRouter(
    prefix="/api/v1/search",
    tags=["api_v1", "search"],
)


@search_router.post("/{project_id}")
async def semantic_search(request: Request, project_id: str, body: SearchRequest):
    """Return the chunks most semantically similar to the query text."""
    controller = SearchController(
        embedding_client=request.app.embedding_client,
        vectordb_client=request.app.vectordb_client,
    )
    results = await run_in_threadpool(
        controller.search, project_id, body.text, body.limit
    )
    if results is None:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.PROJECT_INDEXING_FAILED.value},
        )
    return JSONResponse(content={"signal": ResponseSignal.GENERATION_SUCCESS.value, "results": results})
