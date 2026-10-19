from pydantic import BaseModel, Field, field_validator
from typing import Optional
from bson import ObjectId


class Project(BaseModel):
    id: Optional[ObjectId] = Field(default=None, alias="_id")
    project_id: str = Field(..., min_length=1)

    # Validator for project_id
    @field_validator("project_id")
    def validate_project_id(cls, value):
        if not value.isalnum():
            raise ValueError("project_id must be alphanumeric")
        return value

    class Config:
        arbitrary_types_allowed = True  # Allow ObjectId type

    # create indexes for the project collection
    @classmethod
    def get_indexes(cls):
        return [
            {
                "key": [("project_id", 1)],
                "name": "project_id_index",
                "unique": True,
            }
        ]
