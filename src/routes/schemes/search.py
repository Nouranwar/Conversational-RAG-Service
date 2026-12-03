from pydantic import BaseModel, Field
from typing import Optional


class SearchRequest(BaseModel):
    text: str = Field(..., min_length=1)
    limit: Optional[int] = Field(default=5, ge=1, le=50)
