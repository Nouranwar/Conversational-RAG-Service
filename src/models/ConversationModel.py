from datetime import datetime, timezone

from bson.objectid import ObjectId

from .BaseDataModel import BaseDataModel
from .db_schemes import Conversation, Message
from .enums.DataBaseEnum import DataBaseEnum


class ConversationModel(BaseDataModel):

    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.collection = self.db_client[DataBaseEnum.Collection_CONVERSATION_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.Collection_CONVERSATION_NAME.value not in all_collections:
            for index in Conversation.get_indexes():
                await self.collection.create_index(
                    index["key"], name=index["name"], unique=index["unique"]
                )

    @staticmethod
    def _query(project_id: ObjectId, conversation_id: str):
        if not ObjectId.is_valid(conversation_id):
            return None
        return {"_id": ObjectId(conversation_id), "conversation_project_id": project_id}

    async def create_conversation(self, project_id: ObjectId, messages: list[Message]) -> str:
        conversation = Conversation(conversation_project_id=project_id, messages=messages)
        result = await self.collection.insert_one(
            conversation.model_dump(by_alias=True, exclude={"id"})
        )
        return str(result.inserted_id)

    async def get_conversation(self, project_id: ObjectId, conversation_id: str):
        """The conversation of this project, or None (unknown id, or another project's)."""
        query = self._query(project_id, conversation_id)
        record = await self.collection.find_one(query) if query else None
        return Conversation(**record) if record else None

    async def get_recent_messages(
        self, project_id: ObjectId, conversation_id: str, limit: int
    ) -> list[Message] | None:
        """The last `limit` messages, oldest first; None when the conversation is not found."""
        conversation = await self.get_conversation(project_id, conversation_id)
        if conversation is None:
            return None
        return conversation.messages[-limit:] if limit > 0 else []

    async def append_messages(self, conversation_id: str, messages: list[Message]) -> None:
        await self.collection.update_one(
            {"_id": ObjectId(conversation_id)},
            {
                "$push": {"messages": {"$each": [m.model_dump() for m in messages]}},
                "$set": {"updated_at": datetime.now(timezone.utc)},
            },
        )

    async def delete_conversation(self, project_id: ObjectId, conversation_id: str) -> int:
        query = self._query(project_id, conversation_id)
        if not query:
            return 0
        result = await self.collection.delete_one(query)
        return result.deleted_count
