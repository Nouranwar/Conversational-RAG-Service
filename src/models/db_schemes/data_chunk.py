from pydantic import BaseModel, Field, field_validator
from typing import Optional
from bson import ObjectId


class DataChunk(BaseModel):
    id: Optional[ObjectId] = Field(default=None, alias="_id")
    chunk_text: str = Field(..., min_length=1)  # The text content of the data chunk
    chunk_metadata: dict  # Metadata associated with the data chunk
    chunk_order: int = Field(..., gt=0)  # The order of the chunk in the original file
    chunk_project_id: ObjectId  # The project ID associated with the chunk

    class Config:
        arbitrary_types_allowed = True  # Allow ObjectId type
