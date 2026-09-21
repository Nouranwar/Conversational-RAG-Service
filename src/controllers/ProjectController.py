from .BaseController import BaseController
from fastapi import UploadFile
import os


class ProjectController(BaseController):

    def __init__(self):
        super().__init__()

    def get_project_path(self, project_id: str) -> str:
        """
        Get the path to the project directory based on the project ID.
        """
        project_dir = os.path.join(self.assets_dir, project_id)

        if not os.path.exists(project_dir):
            os.makedirs(project_dir)  # Create the directory if it doesn't exist

        return project_dir    
