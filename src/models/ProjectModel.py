from .BaseDataModel import BaseDataModel
from .db_schemes import Project
from .enums.DataBaseEnum import DataBaseEnum


# ProjectModel class for managing project-related database operations
class ProjectModel(BaseDataModel):
    def __init__(self, db_client: object):
        super().__init__(db_client)
        self.collectin = self.db_client[DataBaseEnum.Collection_PROJECTS_NAME.value]

    async def create_project(self, project: Project):

        result = await self.collectin.insert_one(
            project.model_dump(by_alias=True, exclude_unset=True)
        )
        project._id = result.inserted_id

        return project

    async def get_project_or_create_one(self, project_id: str):

        record = await self.collectin.find_one({"project_id": project_id})

        if record is None:

            project = Project(project_id=project_id)

            project = await self.create_project(project=project)

            return project

        return Project(**record)

    async def get_all_projects(self, page: int = 1, page_size: int = 10):
        # count total number of documents
        total_count = await self.collectin.count_documents({})

        # calculate the number of documents to skip based on the page number and page size
        total_pages = total_count // page_size
        if total_count % page_size > 0:
            total_pages += 1

        cursor = self.collectin.find({}).skip((page - 1) * page_size).limit(page_size)
        projects = [Project(**document) async for document in cursor]

        return projects, total_pages
