from qdrant_client import QdrantClient, models
from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import DistanceMehodEnums
import logging
import time
import uuid
from typing import List


class QdrantDBProvider(VectorDBInterface):
    def __init__(self, db_path: str, distance_method: str):

        self.client = None
        self.db_path = db_path
        self.distance_method = None

        distance_methods = {
            DistanceMehodEnums.DOT.value: models.Distance.DOT,
            DistanceMehodEnums.COSINE.value: models.Distance.COSINE,
        }

        try:
            self.distance_method = distance_methods[distance_method]
        except KeyError:
            raise ValueError(f"Invalid distance method: {distance_method}") from None

        self.logger = logging.getLogger(__name__)

    def connect(self):
        self.client = QdrantClient(path=self.db_path)
        try:
            collections = [c.name for c in self.client.get_collections().collections]
        except Exception:
            collections = "unknown"
        self.logger.info(
            "Qdrant connected (local storage): path=%s distance=%s collections=%s",
            self.db_path,
            self.distance_method.value,
            collections,
        )

    def disconnect(self):
        if self.client is not None:
            # closing releases the lock a local Qdrant folder holds while it is open
            self.client.close()
            self.logger.info("Qdrant storage closed: path=%s", self.db_path)
        self.client = None

    def _count_points(self, collection_name: str, count_filter=None):
        """Exact number of points (matching the filter), or None: only used for log messages."""
        try:
            return self.client.count(
                collection_name=collection_name, count_filter=count_filter, exact=True
            ).count
        except Exception:
            self.logger.debug("Could not count points in %s", collection_name, exc_info=True)
            return None

    def _warn_if_size_mismatch(self, collection_name: str, embedding_size: int):
        try:
            stored_size = getattr(
                self.client.get_collection(collection_name).config.params.vectors, "size", None
            )
        except Exception:
            self.logger.debug("Could not read %s config", collection_name, exc_info=True)
            return
        if stored_size is not None and stored_size != embedding_size:
            self.logger.warning(
                "Collection %s stores %s-dimensional vectors but the embedding model produces "
                "%s: inserts and searches will fail until you re-index with do_reset=true",
                collection_name,
                stored_size,
                embedding_size,
            )

    def is_collection_existed(self, collection_name: str) -> bool:
        return self.client.collection_exists(collection_name)

    def list_collections(
        self,
    ) -> List[str]:
        return self.client.get_collection_names()

    def get_collection_info(self, collection_name: str) -> dict:
        return self.client.get_collection(collection_name)

    def delete_collection(self, collection_name: str):
        if self.is_collection_existed(collection_name):
            points = self._count_points(collection_name)
            # In local mode the collection's folder is removed with rmtree(ignore_errors=True).
            # Where that fails silently (e.g. Windows keeps the sqlite file open), the old points
            # are loaded again when the collection is re-created, so empty it first.
            self.client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(filter=models.Filter()),
            )
            result = self.client.delete_collection(collection_name)
            self.logger.info(
                "Deleted Qdrant collection %s (%s points)", collection_name, points
            )
            return result
        self.logger.debug("Delete skipped: collection %s does not exist", collection_name)

    def create_collection(
        self, collection_name: str, embedding_size: int, do_reset: bool = False
    ):
        if do_reset:
            self.logger.info("Resetting Qdrant collection %s", collection_name)
            _ = self.delete_collection(collection_name)

        if not self.is_collection_existed(collection_name):
            _ = self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_size,
                    distance=self.distance_method,
                ),
            )
            self.logger.info(
                "Created Qdrant collection %s (size=%s, distance=%s)",
                collection_name,
                embedding_size,
                self.distance_method.value,
            )
            return True
        else:
            self._warn_if_size_mismatch(collection_name, embedding_size)
            return False

    def insert_one(
        self,
        collection_name: str,
        text: str,
        vector: list,
        metadata: dict = None,
        record_id: str = None,
    ):
        if not self.is_collection_existed(collection_name):
            raise ValueError(f"Collection {collection_name} does not exist")

        try:
            _ = self.client.upsert(
                collection_name=collection_name,
                points=[
                    models.PointStruct(
                        id=record_id or str(uuid.uuid4()),
                        vector=vector,
                        payload={
                            "text": text,
                            "metadata": metadata,
                        },
                    )
                ],
            )
        except Exception:
            self.logger.exception("Qdrant upsert failed for one point in %s", collection_name)
            return False

        self.logger.debug("Upserted 1 point into %s", collection_name)
        return True

    def insert_many(
        self,
        collection_name: str,
        texts: List[str],
        vectors: List[list],
        metadatas: List[dict] = None,
        record_ids: List[str] = None,
        batch_size: int = 50,
    ):
        if metadatas is None:
            metadatas = [None] * len(texts)

        if record_ids is None:
            record_ids = [None] * len(texts)

        started = time.perf_counter()
        stored = 0

        for i in range(0, len(texts), batch_size):
            batch_end = i + batch_size
            batch_texts = texts[i:batch_end]
            batch_vectors = vectors[i:batch_end]
            batch_metadatas = metadatas[i:batch_end]
            batch_ids = record_ids[i:batch_end]

            batch_records = [
                models.PointStruct(
                    id=batch_ids[x] or str(uuid.uuid4()),
                    vector=batch_vectors[x],
                    payload={
                        "text": batch_texts[x],
                        "metadata": batch_metadatas[x],
                    },
                )
                for x in range(len(batch_texts))
            ]
            try:
                _ = self.client.upsert(
                    collection_name=collection_name,
                    points=batch_records,
                )
            except Exception:
                # batches before this one are already stored
                self.logger.exception(
                    "Qdrant upsert failed in %s: %s of %s points stored before the failure",
                    collection_name,
                    stored,
                    len(texts),
                )
                return False
            stored += len(batch_records)

        self.logger.info(
            "Upserted %s points into %s (batch size %s, %.2fs)",
            stored,
            collection_name,
            batch_size,
            time.perf_counter() - started,
        )
        return True

    def get_existing_ids(self, collection_name: str, record_ids: list) -> set:
        if not record_ids or not self.is_collection_existed(collection_name):
            return set()
        found = self.client.retrieve(
            collection_name=collection_name,
            ids=record_ids,
            with_payload=False,
            with_vectors=False,
        )
        return {str(point.id) for point in found}

    def delete_by_metadata(self, collection_name: str, key: str, value: str):
        if not self.is_collection_existed(collection_name):
            self.logger.debug(
                "Delete by metadata skipped: collection %s does not exist", collection_name
            )
            return False

        metadata_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key=f"metadata.{key}",
                    match=models.MatchValue(value=value),
                )
            ]
        )
        count = self._count_points(collection_name, metadata_filter)
        self.client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(filter=metadata_filter),
        )
        # nothing to delete is the normal case for a file processed for the first time
        self.logger.log(
            logging.INFO if count else logging.DEBUG,
            "Deleted %s points from %s where metadata.%s=%s",
            "?" if count is None else count,
            collection_name,
            key,
            value,
        )
        return True

    def search_by_vector(
        self,
        collection_name: str,
        vector: list,
        limit: int = 10,
    ):
        hits = self.client.query_points(
            collection_name=collection_name,
            query=vector,
            limit=limit,
            with_payload=True,
        ).points
        self.logger.debug(
            "Qdrant search in %s: limit=%s hits=%s top_score=%s",
            collection_name,
            limit,
            len(hits),
            hits[0].score if hits else None,
        )
        return hits
