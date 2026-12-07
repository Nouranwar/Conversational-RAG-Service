from .BaseDataModel import BaseDataModel
from .db_schemes import Project
from .enums.DataBaseEnum import DataBaseEnum


# ProjectModel class for managing project-related database operations
class ProjectModel(BaseDataModel):
    def __init__(self, db_client: object):
        super().__init__(db_client)
        self.collectin = self.db_client[DataBaseEnum.Collection_PROJECT_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client=db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.Collection_PROJECT_NAME.value not in all_collections:
            self.collectin = self.db_client[DataBaseEnum.Collection_PROJECT_NAME.value]
            indexes = Project.get_indexes()
            for index in indexes:
                await self.collectin.create_index(
                    index["key"],
                    name=index["name"],
                    unique=index["unique"],
                )

    async def create_project(self, project: Project):

        result = await self.collectin.insert_one(
            project.model_dump(by_alias=True, exclude_unset=True)
        )
        project.id = result.inserted_id

        return project

    async def get_project(self, project_id: str):
        """The project, or None; unlike get_project_or_create_one it never creates one."""
        record = await self.collectin.find_one({"project_id": project_id})
        return Project(**record) if record else None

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
