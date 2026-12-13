import logging
import time
import uuid
from typing import List

from models.enums.LLMEnums import DocumentTypeEnums
from .BaseController import BaseController

logger = logging.getLogger(__name__)


class EmbeddingController(BaseController):
    """Embeds chunk texts and stores the vectors in the vector DB."""

    def __init__(self, embedding_client, vectordb_client):
        super().__init__()
        self.embedding_client = embedding_client
        self.vectordb_client = vectordb_client

    @property
    def embedding_batch_size(self) -> int:
        return max(1, self.app_settings.EMBEDDING_BATCH_SIZE)

    @staticmethod
    def point_id(chunk_id: str) -> str:
        # Qdrant ids must be unsigned ints or UUIDs; derive a stable UUID from the Mongo id
        return str(uuid.uuid5(uuid.NAMESPACE_OID, str(chunk_id)))

    def delete_file_vectors(self, project_id: str, file_id) -> None:
        """Remove only the vectors that were built from this file."""
        self.vectordb_client.delete_by_metadata(
            collection_name=self.get_collection_name(project_id),
            key="file_id",
            value=str(file_id),
        )

    def reset_collection(self, project_id: str) -> None:
        """Drop the project's vectors and start from an empty collection."""
        self.vectordb_client.create_collection(
            collection_name=self.get_collection_name(project_id),
            embedding_size=self.embedding_client.embedding_size,
            do_reset=True,
        )

    def index_chunks(
        self,
        project_id: str,
        chunks: List,
        batch_size: int = 50,
    ) -> int:
        """Embed the chunks that are not in the collection yet and add them; vectors already
        there are kept as they are (chunks never change, so re-embedding them would only cost
        API calls). Returns how many of `chunks` are in the collection afterwards."""
        started = time.perf_counter()
        collection = self.get_collection_name(project_id)
        self.vectordb_client.create_collection(
            collection_name=collection,
            embedding_size=self.embedding_client.embedding_size,
        )

        ids_in_batch = [self.point_id(chunk.id) for chunk in chunks]
        already = self.vectordb_client.get_existing_ids(collection, ids_in_batch)

        pending = [c for c in chunks if self.point_id(c.id) not in already]

        # Batch embedding: EMBEDDING_BATCH_SIZE chunks per API request, not one request each.
        texts, vectors, metadatas, ids = [], [], [], []
        skipped = 0
        for start in range(0, len(pending), self.embedding_batch_size):
            group = pending[start : start + self.embedding_batch_size]
            group_vectors = self.embedding_client.embed_texts(
                texts=[c.chunk_text for c in group],
                document_type=DocumentTypeEnums.DOCUMENT.value,
            )
            if group_vectors is None:  # the embedding client logged the cause
                skipped += len(group)  # a repeat of the request embeds only what is missing
                continue
            for chunk, vector in zip(group, group_vectors):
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
            return len(already)

        ok = self.vectordb_client.insert_many(
            collection_name=collection,
            texts=texts,
            vectors=vectors,
            metadatas=metadatas,
            record_ids=ids,
            batch_size=batch_size,
        )
        if not ok:  # Qdrant logged the cause and how many points were stored
            return len(already)

        logger.log(
            logging.WARNING if skipped else logging.INFO,
            "Indexed %s/%s chunks of project %s into %s%s%s (%.2fs)",
            len(texts) + len(already),
            len(chunks),
            project_id,
            collection,
            f", {len(already)} were already there" if already else "",
            f", {skipped} skipped: embedding request failed" if skipped else "",
            time.perf_counter() - started,
        )
        return len(texts) + len(already)
