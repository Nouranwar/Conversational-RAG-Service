from pydantic import BaseModel, Field, field_validator
from typing import Optional
from bson import ObjectId
from datetime import datetime, timezone


class File(BaseModel):
    id: Optional[ObjectId] = Field(default=None, alias="_id")
    file_project_id: ObjectId
    file_type: str = Field(..., min_length=1)
    file_name: str = Field(..., min_length=1)
    file_size: int = Field(ge=0, default=0)
    file_hash: Optional[str] = None  # sha256 of the content, to spot re-uploads
    file_config: dict = Field(default=dict)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        alias="createdAt",
    )

    class Config:
        arbitrary_types_allowed = True

    # create indexes for the chunk collection
    @classmethod
    def get_indexes(cls):
        return [
            {
                "key": [("file_project_id", 1)],
                "name": "file_project_id_index",
                "unique": False,
            },
            {
                "key": [("file_project_id", 1), ("file_name", 1)],
                "name": "file_project_id_name_index",
                "unique": True,
            },
        ]
