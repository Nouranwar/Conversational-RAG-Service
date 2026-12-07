from fastapi import APIRouter, Depends, UploadFile, status, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from helpers.config import get_settings, Settings
from controllers import DataController, ProjectController, ProcessController
from controllers.EmbeddingController import EmbeddingController
import aiofiles
import hashlib
from models import ResponseSignal
import logging
from routes.schemes.data import ProcessRequest, DeleteFileRequest
from models.ProjectModel import ProjectModel
from models.ChunkModel import ChunkModel
from models.db_schemes import DataChunk, File
from models.FileModel import FileModel
from models.enums.FileTypeEnum import FileTypeEnum
import os
from bson import ObjectId

logger = logging.getLogger(__name__)

data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1", "data"],
)


# endpoint to upload a file for a specific project
@data_router.post("/upload/{project_id}")
async def upload_data(
    Request: Request,
    project_id: str,
    file: UploadFile,
    app_settings: Settings = Depends(get_settings),
):

    # get the project
    project_model = await ProjectModel.create_instance(db_client=Request.app.db_client)
    # get the project or create one if it doesn't exist
    project = await project_model.get_project_or_create_one(project_id=project_id)

    # validate the file properties
    data_controller = DataController()

    is_valid, result_signal = data_controller.validate_uploaded_file(file=file)

    if not is_valid:
        logger.warning(
            "Upload rejected for project %s: %s (file=%s, type=%s)",
            project_id,
            result_signal,
            file.filename,
            file.content_type,
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST, content={"signal": result_signal}
        )

    project_dir_path = ProjectController().get_project_path(project_id=project_id)
    file_path, file_id = data_controller.generate_unique_filepath(
        orig_file_name=file.filename, project_id=project_id
    )

    file_hash = hashlib.sha256()
    try:
        async with aiofiles.open(file_path, "wb") as f:
            while chunk := await file.read(app_settings.FILE_DEFAULT_CHUNK_SIZE):
                file_hash.update(chunk)
                await f.write(chunk)
    except Exception:

        logger.exception(
            "Error while saving upload %s of project %s", file.filename, project_id
        )

        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.FILE_UPLOAD_FAILED.value},
        )

    file_model = await FileModel.create_instance(db_client=Request.app.db_client)

    # the same content again: keep the existing file (and its chunks) instead of a second copy
    for existing in await file_model.get_files_by_hash(project.id, file_hash.hexdigest()):
        if os.path.exists(os.path.join(project_dir_path, existing.file_name)):
            os.remove(file_path)
            logger.info(
                "Duplicate upload ignored for project %s: %s already stored as %s",
                project_id,
                file.filename,
                existing.file_name,
            )
            return JSONResponse(
                content={
                    "signal": ResponseSignal.FILE_ALREADY_EXISTS.value,
                    "file_id": str(existing.id),
                }
            )

    # store the file in the database
    file_resource = File(
        file_project_id=project.id,
        file_type=FileTypeEnum.FILE.value,
        file_name=file_id,
        file_size=os.path.getsize(file_path),
        file_hash=file_hash.hexdigest(),
    )

    file_record = await file_model.create_file(file=file_resource)

    logger.info(
        "Uploaded %s to project %s: file_id=%s size=%s bytes sha256=%s",
        file.filename,
        project_id,
        file_record.id,
        file_resource.file_size,
        file_resource.file_hash[:12],
    )
    return JSONResponse(
        content={
            "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
            "file_id": str(file_record.id),
        }
    )


async def replace_file_chunks(
    chunk_model, embedding_controller, project_id: str, file_db_id, new_chunks: list
):
    """Swap a file's chunks (and its vectors) for new ones without ever losing the old data
    to a failure: the new chunks are saved first, and only then are the old chunks and
    vectors removed. If anything fails in between, the new chunks are removed again and the
    file is left as it was (if its old vectors were already gone, POST /embed/index adds
    them back). Returns (chunks inserted, old chunks replaced)."""
    
    old_ids = await chunk_model.get_chunk_ids_by_file_id(file_id=file_db_id)
    new_ids = [chunk.id for chunk in new_chunks]

    async def undo_new_chunks():
        try:
            await chunk_model.delete_chunks_by_ids(new_ids)
        except Exception:
            logger.exception(
                "Could not remove the new chunks of file %s after a failure", file_db_id
            )

    try:
        inserted = await chunk_model.insert_many_chunks(chunks=new_chunks)
    except Exception:
        await undo_new_chunks()  # drop a partial insert; nothing old was touched
        raise

    try:
        await run_in_threadpool(
            embedding_controller.delete_file_vectors, project_id, file_db_id
        )
        await chunk_model.delete_chunks_by_ids(old_ids)
    except Exception:
        logger.warning(
            "Replacing the chunks of file %s failed: the new chunks were removed and the "
            "previous ones are kept (run /embed/index if their vectors are missing)",
            file_db_id,
        )
        await undo_new_chunks()
        raise

    return inserted, len(old_ids)


# endpoint to process the uploaded file for a specific project
@data_router.post("/process/{project_id}")
async def process_data(
    Request: Request,
    project_id: str,
    Process_request: ProcessRequest,
):
    """Split the project's files into chunks (stored in MongoDB).

    do_reset=false: process the given file (or every file) and replace only those files'
                    chunks; the rest of the project is untouched.
    do_reset=true:  process every file again and drop the project's chunks left over from
                    anything else.
    Old chunks and vectors are removed only after the new chunks are saved, so a failure
    never loses data. The vector collection is never dropped here: that is POST /embed/index
    with do_reset.
    """

    file_id = Process_request.file_id
    chunk_size = Process_request.chunk_size
    overlap_size = Process_request.overlap
    do_reset = Process_request.do_reset

    logger.info(
        "Processing project %s: file_id=%s chunk_size=%s overlap=%s do_reset=%s",
        project_id,
        file_id or "all files",
        chunk_size,
        overlap_size,
        do_reset,
    )

    project_model = await ProjectModel.create_instance(db_client=Request.app.db_client)
    project = await project_model.get_project_or_create_one(project_id=project_id)

    # get all files in the project or only the file specified in the request
    file_model = await FileModel.create_instance(db_client=Request.app.db_client)

    project_files_ids = {}

    if Process_request.file_id:
        file_recod = await file_model.get_file_record(
            file_project_id=project.id, file_name=Process_request.file_id
        )
        if file_recod is None:
            logger.warning(
                "Process: file %s not found in project %s", file_id, project_id
            )
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"signal": ResponseSignal.FILE_NOT_FOUND.value},
            )
        project_files_ids = {
            file_recod.id: file_recod.file_name,
        }

    else:

        project_files = await file_model.get_all_project_files(
            file_project_id=project.id, file_type=FileTypeEnum.FILE.value
        )

        project_files_ids = {record.id: record.file_name for record in project_files}

    if len(project_files_ids) == 0:
        logger.warning("Process: project %s has no files to process", project_id)
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"signal": ResponseSignal.FILE_NOT_FOUND.value},
        )

    process_controller = ProcessController(project_id=project_id)

    no_records = 0
    no_fles = 0
    new_chunk_ids = []

    chunk_model = await ChunkModel.create_instance(
        db_client=Request.app.db_client,
    )

    # A file's chunks and vectors are replaced by replace_file_chunks (new first, old after),
    # so re-processing never leaves the old text searchable next to the new one. New chunks
    # become searchable after POST /embed/index.
    embedding_controller = EmbeddingController(
        embedding_client=Request.app.embedding_client,
        vectordb_client=Request.app.vectordb_client,
    )

    for _id, file_id in project_files_ids.items():
        file_content = process_controller.get_file_content(file_id=file_id)

        if file_content is None:
            continue  # ProcessController logged why the file could not be loaded

        file_chunks = process_controller.process_file_content(
            file_content=file_content,
            chunk_size=chunk_size,
            overlap_size=overlap_size,
        )

        if file_chunks is None or len(file_chunks) == 0:
            logger.warning(
                "Process: file %s of project %s produced no chunks", file_id, project_id
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.PROCESSING_FAILED.value},
            )

        file_chunks_records = [
            DataChunk(
                _id=ObjectId(),  # known up front so a failed replace can remove exactly these
                chunk_text=chunk.page_content,
                chunk_metadata=chunk.metadata,
                chunk_order=i + 1,
                chunk_project_id=project.id,
                chunk_file_id=_id,
            )
            for i, chunk in enumerate(file_chunks)
        ]

        # re-processing a file replaces its chunks (and their vectors), not adds a second copy
        inserted, replaced = await replace_file_chunks(
            chunk_model, embedding_controller, project_id, _id, file_chunks_records
        )
        new_chunk_ids.extend(chunk.id for chunk in file_chunks_records)
        logger.info(
            "Processed %s: %s chunks stored (%s old chunks replaced)",
            file_id,
            inserted,
            replaced,
        )
        no_records += inserted
        no_fles += 1

    if do_reset:
        if no_fles == len(project_files_ids):
            # every file was processed again: what is left of the project's old chunks belongs
            # to files that no longer exist
            leftovers = await chunk_model.get_project_chunk_refs_except(
                project.id, new_chunk_ids
            )
            for orphan_file_id in {ref["chunk_file_id"] for ref in leftovers}:
                await run_in_threadpool(
                    embedding_controller.delete_file_vectors, project_id, orphan_file_id
                )
            deleted = await chunk_model.delete_chunks_by_ids(
                [ref["_id"] for ref in leftovers]
            )
            logger.info(
                "do_reset: removed %s leftover chunks of project %s", deleted, project_id
            )
        else:
            logger.warning(
                "do_reset: %s of %s files could not be processed, so the project's old chunks "
                "were kept",
                len(project_files_ids) - no_fles,
                len(project_files_ids),
            )

    # no file processed: the reason was logged where it happened (e.g. file missing on disk)
    logger.log(
        logging.INFO if no_fles else logging.WARNING,
        "Processing project %s done: %s files, %s chunks%s",
        project_id,
        no_fles,
        no_records,
        " (run /embed/index to make them searchable)" if no_records else "",
    )

    return JSONResponse(
        content={
            "Signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "Inserted chunks": no_records,
            "Processed files": no_fles,
        }
    )



# endpoint to delete a file for good: record, chunks, vectors and the stored file

# file record, chunks, vectors and stored file.

@data_router.delete("/")
async def delete_file(Request: Request, body: DeleteFileRequest):
    """
    Remove a file from every place that holds it.

    project_id is required.
    Provide either file_id (MongoDB ID) or file_name.

    Order: vectors -> chunks -> stored file -> file record.
    """

    project_id = body.project_id
    file_identifier = body.file_id or body.file_name

    # 1. Get project
    project_model = await ProjectModel.create_instance(
        db_client=Request.app.db_client
    )

    project = await project_model.get_project(
        project_id=project_id
    )

    if project is None:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={
                "signal": ResponseSignal.PROJECT_NOT_FOUND.value
            },
        )

    # 2. Get file record
    file_model = await FileModel.create_instance(
        db_client=Request.app.db_client
    )

    if body.file_id:
        record = await file_model.get_file_by_id(
            file_project_id=project.id,
            file_id=body.file_id
        )
    else:
        record = await file_model.get_file_record(
            file_project_id=project.id,
            file_name=body.file_name
        )

    if record is None:
        logger.warning(
            "Delete: file %s not found in project %s",
            file_identifier,
            project_id
        )

        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={
                "signal": ResponseSignal.FILE_NOT_FOUND.value
            },
        )

    # 3. Ensure the stored file is inside the project's folder
    project_dir = os.path.realpath(
        os.path.join(ProjectController().files_dir, project_id)
    )

    file_path = os.path.realpath(
        os.path.join(project_dir, record.file_name)
    )

    if os.path.commonpath(
        [project_dir, file_path]
    ) != project_dir:
        logger.error(
            "Delete refused: file %s of project %s points outside its folder",
            record.id,
            project_id,
        )

        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.FILE_DELETE_FAILED.value
            },
        )

    # 4. Create required controllers
    chunk_model = await ChunkModel.create_instance(
        db_client=Request.app.db_client
    )

    embedding_controller = EmbeddingController(
        embedding_client=Request.app.embedding_client,
        vectordb_client=Request.app.vectordb_client,
    )

    try:
        # 5. Delete vectors from Qdrant
        await run_in_threadpool(
            embedding_controller.delete_file_vectors,
            project_id,
            record.id
        )

        # 6. Delete chunks from MongoDB
        chunk_ids = await chunk_model.get_chunk_ids_by_file_id(
            file_id=record.id
        )

        chunks_deleted = await chunk_model.delete_chunks_by_ids(
            chunk_ids
        )

        # 7. Delete the physical stored file
        file_removed = True

        try:
            os.remove(file_path)
        except FileNotFoundError:
            file_removed = False

        # 8. Delete file metadata from MongoDB
        await file_model.delete_file(
            file_id=record.id
        )

    except Exception:
        logger.exception(
            "Deleting file %s of project %s failed; "
            "repeat the request to finish",
            record.id,
            project_id,
        )

        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "signal": ResponseSignal.FILE_DELETE_FAILED.value
            },
        )

    # 9. Log successful deletion
    logger.info(
        "Deleted file %s (%s) of project %s: "
        "%s chunks, vectors, stored file %s",
        record.id,
        record.file_name,
        project_id,
        chunks_deleted,
        "removed" if file_removed else "was already missing",
    )

    return JSONResponse(
        content={
            "signal": ResponseSignal.FILE_DELETE_SUCCESS.value,
            "file_id": str(record.id),
            "deleted_chunks": chunks_deleted,
        }
    )
