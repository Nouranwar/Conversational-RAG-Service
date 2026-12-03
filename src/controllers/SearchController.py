from stores.llm.LLMEnums import DocumentTypeEnums
from .BaseController import BaseController


class SearchController(BaseController):
    """Runs semantic search over a project's indexed chunks."""

    def __init__(self, embedding_client, vectordb_client):
        super().__init__()
        self.embedding_client = embedding_client
        self.vectordb_client = vectordb_client

    def search(self, project_id: str, text: str, limit: int = 5):
        """Embed the query and return the nearest chunks as plain dicts, or None on failure."""
        collection = self.get_collection_name(project_id)
        if not self.vectordb_client.is_collection_existed(collection):
            return None

        vector = self.embedding_client.embed_text(
            text=text, document_type=DocumentTypeEnums.QUERY.value
        )
        if vector is None:
            return None

        hits = self.vectordb_client.search_by_vector(
            collection_name=collection, vector=vector, limit=limit
        )
        return [
            {
                "score": hit.score,
                "text": (hit.payload or {}).get("text"),
                "metadata": (hit.payload or {}).get("metadata"),
            }
            for hit in hits
        ]
