from .BaseDataModel import BaseDataModel
from .db_schemes.files import File
from .enums.DataBaseEnum import DataBaseEnum
from bson.objectid import ObjectId


class FileModel(BaseDataModel):
    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.collection = self.db_client[DataBaseEnum.COLLEECTION_FILE_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.COLLEECTION_FILE_NAME.value not in all_collections:
            self.collection = self.db_client[DataBaseEnum.COLLEECTION_FILE_NAME.value]
            indexes = File.get_indexes()  # get the indexes for the file collection
            for index in indexes:
                await self.collection.create_index(
                    index["key"],
                    name=index["name"],
                    unique=index["unique"],
                )

    async def create_file(self, file: File):
        result = await self.collection.insert_one(
            file.model_dump(by_alias=True, exclude_unset=True)
        )
        file.id = result.inserted_id
        return file

    async def get_all_project_files(
        self,
        file_project_id: str,
        file_type: str,
    ):
        result = await self.collection.find(
            {
                "file_project_id": (
                    ObjectId(file_project_id)
                    if isinstance(file_project_id, str)
                    else file_project_id
                ),
                "file_type": file_type,
            }
        ).to_list(length=None)
        if result:
            return [File(**result) for result in result]
        return None

    async def get_files_by_hash(self, file_project_id: str, file_hash: str):
        result = await self.collection.find(
            {"file_project_id": file_project_id, "file_hash": file_hash}
        ).to_list(length=None)
        return [File(**record) for record in result]

    async def get_file_record(self, file_project_id: str, file_name: str):
        result = await self.collection.find_one(
            {
                "file_project_id": (
                    ObjectId(file_project_id)
                    if isinstance(file_project_id, str)
                    else file_project_id
                ),
                "file_name": file_name,
            }
        )
        if result:
            return File(**result)
        return None

    async def get_file_by_id(self, file_project_id, file_id: str):
        if not ObjectId.is_valid(file_id):
            return None
        result = await self.collection.find_one(
            {"_id": ObjectId(file_id), "file_project_id": file_project_id}
        )
        return File(**result) if result else None

    async def delete_file(self, file_id: ObjectId) -> int:
        result = await self.collection.delete_one({"_id": file_id})
        return result.deleted_count
