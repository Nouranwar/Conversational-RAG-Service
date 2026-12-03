from typing import Optional

from .base import ResetRequest


class ProcessRequest(ResetRequest):
    file_id: str = None
    chunk_size: Optional[int] = 100
    overlap: Optional[int] = 20
