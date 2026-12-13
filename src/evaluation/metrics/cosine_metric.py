import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from evaluation.metrics.base_metric import BaseMetric
from models.enums.LLMEnums import DocumentTypeEnums


class CosineSimilarityMetric(BaseMetric):

    name = "cosine_similarity"

    def __init__(self, embedding_client) -> None:
        # the project's embedding client (CohereProvider): embed_texts(texts, document_type)
        self._embedding_client = embedding_client

    def _embed_pair(self, reference: str, generated: str):
        # One request for both texts, embedded the same way (as documents): they are
        # compared with each other, not used as a search query against stored documents.
        vectors = self._embedding_client.embed_texts(
            texts=[reference, generated], document_type=DocumentTypeEnums.DOCUMENT.value
        )
        if not vectors or len(vectors) != 2 or not len(vectors[0]) or not len(vectors[1]):
            raise RuntimeError("Embedding generation failed.")
        return tuple(np.asarray(v, dtype=np.float32).reshape(1, -1) for v in vectors)

    def compute(self, reference: str, generated: str) -> dict[str, float]:
        if not reference.strip() or not generated.strip():
            raise ValueError("Reference and generated answers must be non-empty.")

        ref_vec, gen_vec = self._embed_pair(reference, generated)

        if ref_vec.shape[1] != gen_vec.shape[1]:
            raise ValueError("Embedding dimensions do not match.")

        return {"cosine_similarity": float(cosine_similarity(ref_vec, gen_vec)[0][0])}
