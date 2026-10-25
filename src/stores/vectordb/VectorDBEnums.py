from enum import Enum


class VectorDBEnums(Enum):
    QDRANT = "qdrant"


class DistanceMehodEnums(Enum):
    COSINE = "cosine"
    DOT = "dot"
