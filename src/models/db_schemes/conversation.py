from pydantic import BaseModel, Field
from typing import Literal, Optional
from bson import ObjectId
from datetime import datetime, timezone


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    # the documents an answer cites (assistant messages only)
    sources: Optional[list[dict]] = None


class Conversation(BaseModel):
    """A chat. Its messages live inside the document, so a question and its answer are
    saved together, in one atomic write."""

    id: Optional[ObjectId] = Field(default=None, alias="_id")
    conversation_project_id: ObjectId
    messages: list[Message] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    class Config:
        arbitrary_types_allowed = True

    @classmethod
    def get_indexes(cls):
        return [
            {
                "key": [("conversation_project_id", 1)],
                "name": "conversation_project_id_index",
                "unique": False,
            }
        ]
