from typing import Optional

from pydantic import BaseModel, Field, model_validator

from helpers.config import get_settings


class SearchRequest(BaseModel):
    text: str = Field(..., min_length=1)
    # when omitted, RETRIEVAL_TOP_K from the settings is used
    limit: Optional[int] = Field(default=None, ge=1, le=50)

    @model_validator(mode="after")
    def fill_default_limit(self):
        if self.limit is None:
            self.limit = get_settings().RETRIEVAL_TOP_K
        return self
