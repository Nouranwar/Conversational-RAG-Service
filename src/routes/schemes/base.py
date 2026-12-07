from pydantic import BaseModel
from typing import Optional


class ResetRequest(BaseModel):
    """Shared base for requests that can wipe existing data before running.
    What do_reset wipes is defined per endpoint (see the route docstrings)."""

    do_reset: Optional[bool] = False
