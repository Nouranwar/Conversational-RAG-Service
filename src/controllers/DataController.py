from .BaseController import BaseController
from src.helpers.config import get_settings, Settings
from fastapi import UploadFile

# Controller class for handling data-related operations
class DataController(BaseController):
    def __init__(self):
        self.app_settings = get_settings()
    def validate_upload_file(self, file: UploadFile):

        # Validate file Type
        if file.content_type not in self.app_settings.FILE_ALLOWED_TYPES:
            raise ValueError(f"Invalid file type. Allowed types: {self.app_settings.FILE_ALLOWED_TYPES}")

        # Validate file size
        file_size_mb = len(file.file.read()) / (1024 * 1024)  # Convert bytes to MB
        if file_size_mb > self.app_settings.FILE_MAX_SIZE_MB:
            raise ValueError(f"File size exceeds the maximum limit of {self.app_settings.FILE_MAX_SIZE_MB} MB")
        
        return True