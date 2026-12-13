from enum import Enum


class ResponseSignal(Enum):

    # File signals
    FILE_VALIDATED_SUCCESS = "file_validate_successfully"
    FILE_TYPE_NOT_SUPPORTED = "file_type_not_supported"
    FILE_SIZE_EXCEEDED = "file_size_exceeded"
    FILE_UPLOAD_SUCCESS = "file_upload_success"
    FILE_UPLOAD_FAILED = "file_upload_failed"
    FILE_ALREADY_EXISTS = "file_already_exists"
    PROCESSING_SUCCESS = "file_processing_success"
    PROCESSING_FAILED = "file_processing_failed"
    FILE_NOT_FOUND = "file_not_found"
    FILE_DELETE_SUCCESS = "file_delete_success"
    FILE_DELETE_FAILED = "file_delete_failed"

    # Generation signals
    PROJECT_INDEXING_FAILED = "project_not_indexed_or_embedding_failed"
    GENERATION_FAILED = "generation_failed_or_no_relevant_chunks"
    GENERATION_SUCCESS = "generation_success"

    # Chat signals
    CHAT_SUCCESS = "chat_success"
    PROJECT_NOT_FOUND = "project_not_found"
    CONVERSATION_NOT_FOUND = "conversation_not_found"
    CONVERSATION_DELETED = "conversation_deleted"

    # Search signals
    SEARCH_SUCCESS = "search_success"
