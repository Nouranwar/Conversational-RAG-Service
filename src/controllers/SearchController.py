import logging
import time

from models.enums.LLMEnums import DocumentTypeEnums
from .BaseController import BaseController

logger = logging.getLogger(__name__)


class SearchController(BaseController):
    """Runs semantic search over a project's indexed chunks (ordered by similarity score)."""

    def __init__(self, embedding_client, vectordb_client):
        super().__init__()
        self.embedding_client = embedding_client
        self.vectordb_client = vectordb_client

    def search(self, project_id: str, text: str, limit: int = 5):
        """Embed the query and return the nearest chunks as plain dicts, or None on failure."""
        started = time.perf_counter()
        collection = self.get_collection_name(project_id)

        if not self.vectordb_client.is_collection_existed(collection):
            logger.warning(
                "Search on project %s: collection %s does not exist (project not indexed)",
                project_id,
                collection,
            )
            return None

        vector = self.embedding_client.embed_text(
            text=text, document_type=DocumentTypeEnums.QUERY.value
        )
        if vector is None:  # the embedding client logged the cause
            return None

        hits = self.vectordb_client.search_by_vector(
            collection_name=collection, vector=vector, limit=limit
        )
        logger.info(
            "Search project=%s limit=%s hits=%s top_score=%s (%.2fs)",
            project_id,
            limit,
            len(hits),
            round(hits[0].score, 4) if hits else None,
            time.perf_counter() - started,
        )
        return [
            {
                "score": hit.score,
                "text": (hit.payload or {}).get("text"),
                "metadata": (hit.payload or {}).get("metadata"),
            }
            for hit in hits
        ]
