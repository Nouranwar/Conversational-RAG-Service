import uuid
from typing import List

from stores.llm.LLMEnums import DocumentTypeEnums
from .BaseController import BaseController


class EmbeddingController(BaseController):
    """Embeds chunk texts and stores the vectors in the vector DB."""

    def __init__(self, embedding_client, vectordb_client):
        super().__init__()
        self.embedding_client = embedding_client
        self.vectordb_client = vectordb_client

    @staticmethod
    def point_id(chunk_id: str) -> str:
        # Qdrant ids must be unsigned ints or UUIDs; derive a stable UUID from the Mongo id
        return str(uuid.uuid5(uuid.NAMESPACE_OID, str(chunk_id)))

    def index_chunks(
        self,
        project_id: str,
        chunks: List,
        do_reset: bool = False,
        batch_size: int = 50,
    ) -> int:
        """Embed chunk texts and upsert them. Returns number of chunks indexed."""
        collection = self.get_collection_name(project_id)
        self.vectordb_client.create_collection(
            collection_name=collection,
            embedding_size=self.embedding_client.embedding_size,
            do_reset=do_reset,
        )

        texts, vectors, metadatas, ids = [], [], [], []
        for chunk in chunks:
            vector = self.embedding_client.embed_text(
                text=chunk.chunk_text, document_type=DocumentTypeEnums.DOCUMENT.value
            )
            
            if vector is None:
                continue
            texts.append(chunk.chunk_text)
            vectors.append(vector)
            metadatas.append(
                {
                    **(chunk.chunk_metadata or {}),
                    "chunk_id": str(chunk.id),
                    "chunk_order": chunk.chunk_order,
                    "file_id": str(chunk.chunk_file_id),
                }
            )
            ids.append(self.point_id(chunk.id))

        if not texts:
            return 0

        ok = self.vectordb_client.insert_many(
            collection_name=collection,
            texts=texts,
            vectors=vectors,
            metadatas=metadatas,
            record_ids=ids,
            batch_size=batch_size,
        )
        return len(texts) if ok else 0
