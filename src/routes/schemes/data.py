from typing import Optional

from pydantic import Field, model_validator, BaseModel

from helpers.config import get_settings
from .base import ResetRequest



class ProcessRequest(ResetRequest):
    file_id: str = None
    # characters; when omitted, TEXT_CHUNK_SIZE / TEXT_CHUNK_OVERLAP from the settings are used
    chunk_size: Optional[int] = Field(default=None, ge=1)
    overlap: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def fill_defaults(self):
        settings = get_settings()
        if self.chunk_size is None:
            self.chunk_size = settings.TEXT_CHUNK_SIZE
        if self.overlap is None:
            self.overlap = settings.TEXT_CHUNK_OVERLAP
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        if self.do_reset and self.file_id:
            raise ValueError(
                "do_reset re-processes the whole project: omit file_id, "
                "or use do_reset=false to re-process just that file"
            )
        return self

class DeleteFileRequest(BaseModel):
    project_id: str
    file_id: str | None = None
    file_name: str | None = None

    @model_validator(mode="after")
    def validate_file_identifier(self):
        if bool(self.file_id) == bool(self.file_name):
            raise ValueError("Provide either file_id or file_name, not both")
        return self