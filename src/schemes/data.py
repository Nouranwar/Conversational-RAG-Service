from pydantic import BaseModel
from typing import Optional


class ProcessRequest(BaseModel):
    file_id: str  # The unique identifier of the file to be processed
    chunk_size: Optional[int] = 100  # Default chunk size if not provided
    overlap: Optional[int] = 20  # Default overlap if not provided
    do_reset: Optional[bool] = False  # Default reset flag if not provided
