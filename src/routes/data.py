from fastapi import FastAPI,APIRouter,Depends,UploadFile,HTTPException
import os
from src.helpers.config import get_settings, Settings
from src.controllers.DataController import DataController
from src.controllers.ProjectController import ProjectController
import aiofiles


# define the base router
data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1", "data"],
)

@data_router.post("/upload/{project_id}")
async def upload_data(
    project_id: str, 
    file: UploadFile,
    app_settings: Settings = Depends(get_settings)
    ):

    # Validate file type and size
    try:
        DataController().validate_upload_file(file=file)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    # Get project directory
    try:
        project_dir_path = ProjectController().get_project_path(project_id)

    except ValueError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e),
        )

    # Build file path
    file_path = os.path.join(project_dir_path, file.filename)

    # Save the uploaded file
    try:
        async with aiofiles.open(file_path, "wb") as f:
            while chunk := await file.read(
                app_settings.FILE_DEFAULT_CHUNK_SIZE
            ):
                await f.write(chunk)

    except OSError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save file: {str(e)}",
        )

    return {
        "message": (
            f"File '{file.filename}' uploaded successfully "
            f"to project '{project_id}'."
        )
    }