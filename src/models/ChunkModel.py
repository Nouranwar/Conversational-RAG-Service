from .BaseDataModel import BaseDataModel
from .db_schemes import DataChunk
from .enums.DataBaseEnum import DataBaseEnum
from bson.objectid import ObjectId
from pymongo import InsertOne


class ChunkModel(BaseDataModel):

    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.collection = self.db_client[DataBaseEnum.Collection_CHUNK_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.Collection_CHUNK_NAME.value not in all_collections:
            self.collection = self.db_client[DataBaseEnum.Collection_CHUNK_NAME.value]
            indexes = DataChunk.get_indexes()
            for index in indexes:
                await self.collection.create_index(
                    index["key"],
                    name=index["name"],
                    unique=index["unique"],
                )

    async def create_chunk(self, chunk: DataChunk):
        result = await self.collection.insert_one(
            chunk.model_dump(by_alias=True, exclude_unset=True)
        )
        chunk._id = result.inserted_id
        return chunk

    async def get_chunk(self, chunk_id: str):
        result = await self.collection.find_one({"_id": ObjectId(chunk_id)})
        if result is None:
            return None
        return DataChunk(**result)

    async def insert_many_chunks(self, chunks: list, batch_size: int = 100):
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]

            operations = [
                InsertOne(chunk.model_dump(by_alias=True, exclude_unset=True))
                for chunk in batch
            ]
            await self.collection.bulk_write(operations)
        return len(chunks)

    async def get_chunk_ids_by_file_id(self, file_id: ObjectId) -> list:
        docs = await self.collection.find({"chunk_file_id": file_id}, {"_id": 1}).to_list(
            length=None
        )
        return [doc["_id"] for doc in docs]

    async def get_project_chunk_refs_except(self, project_id: ObjectId, keep_ids: list):
        """(_id, chunk_file_id) of the project's chunks that are not in keep_ids."""
        return await self.collection.find(
            {"chunk_project_id": project_id, "_id": {"$nin": keep_ids}},
            {"_id": 1, "chunk_file_id": 1},
        ).to_list(length=None)

    async def delete_chunks_by_ids(self, chunk_ids: list):
        if not chunk_ids:
            return 0
        result = await self.collection.delete_many({"_id": {"$in": chunk_ids}})
        return result.deleted_count
