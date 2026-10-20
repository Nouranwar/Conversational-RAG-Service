from pydantic import BaseModel, Field, field_validator
from typing import Optional
from bson import ObjectId


class DataChunk(BaseModel):
    id: Optional[ObjectId] = Field(
        default=None, alias="_id"
    )  # The unique ID of the data chunk
    chunk_text: str = Field(..., min_length=1)  # The text content of the data chunk
    chunk_metadata: dict  # Metadata associated with the data chunk
    chunk_order: int = Field(..., gt=0)  # The order of the chunk in the original file
    chunk_project_id: ObjectId  # The project ID associated with the chunk
    chunk_file_id: ObjectId  # The file ID associated with the chunk

    class Config:
        arbitrary_types_allowed = True  # Allow ObjectId type

    # create indexes for the chunk collection
    @classmethod
    def get_indexes(cls):
        return [
            {
                "key": [("chunk_project_id", 1)],
                "name": "chunk_project_id_index",
                "unique": False,
            },
        ]
