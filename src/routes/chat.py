import logging
from typing import Optional

from fastapi import APIRouter, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from controllers.GenerationController import GenerationController
from helpers.config import get_settings
from models import ResponseSignal
from models.ConversationModel import ConversationModel
from models.db_schemes import Message
from models.ProjectModel import ProjectModel
from routes.schemes.search import SearchRequest

logger = logging.getLogger(__name__)

chat_router = APIRouter(
    prefix="/api/v1/chat",
    tags=["api_v1", "chat"],
)


class ChatRequest(SearchRequest):
    # omit to start a new conversation; send the returned id to continue it
    conversation_id: Optional[str] = None


def _error(code: int, signal: ResponseSignal):
    return JSONResponse(status_code=code, content={"signal": signal.value})


def _message_json(message: Message) -> dict:
    return {
        "role": message.role,
        "content": message.content,
        "sources": message.sources,
        "created_at": message.created_at.isoformat(),
    }


@chat_router.post("/{project_id}")
async def chat(request: Request, project_id: str, body: ChatRequest):
    """Ask a question inside a conversation: follow-ups ("and how fast is it?") are
    understood from the earlier messages. Nothing is saved when the question gets no answer."""
    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    project = await project_model.get_project(project_id=project_id)
    if project is None:
        return _error(status.HTTP_404_NOT_FOUND, ResponseSignal.PROJECT_NOT_FOUND)

    conversation_model = await ConversationModel.create_instance(db_client=request.app.db_client)
    # an even number: the history is made of question/answer pairs
    max_messages = max(0, get_settings().CHAT_HISTORY_MAX_MESSAGES)
    history = []
    if body.conversation_id:
        history = await conversation_model.get_recent_messages(
            project.id, body.conversation_id, max_messages - max_messages % 2
        )
        if history is None:
            return _error(status.HTTP_404_NOT_FOUND, ResponseSignal.CONVERSATION_NOT_FOUND)

    controller = GenerationController(
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        vectordb_client=request.app.vectordb_client,
    )
    answer, chunks, standalone = await run_in_threadpool(
        controller.chat, project_id, body.text, body.limit, history
    )
    if chunks is None:
        return _error(status.HTTP_400_BAD_REQUEST, ResponseSignal.PROJECT_INDEXING_FAILED)
    if not answer:
        return _error(status.HTTP_400_BAD_REQUEST, ResponseSignal.GENERATION_FAILED)

    sources = controller.format_sources(chunks)
    messages = [
        Message(role="user", content=body.text),
        Message(role="assistant", content=answer, sources=sources),
    ]
    if body.conversation_id:
        conversation_id = body.conversation_id
        await conversation_model.append_messages(conversation_id, messages)
    else:
        conversation_id = await conversation_model.create_conversation(project.id, messages)
        logger.info("Conversation %s started in project %s", conversation_id, project_id)

    return JSONResponse(
        content={
            "signal": ResponseSignal.CHAT_SUCCESS.value,
            "conversation_id": conversation_id,
            "answer": answer,
            "sources": sources,
            "standalone_question": standalone,
        }
    )


@chat_router.get("/{project_id}/{conversation_id}")
async def get_conversation(request: Request, project_id: str, conversation_id: str):
    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    project = await project_model.get_project(project_id=project_id)
    conversation_model = await ConversationModel.create_instance(db_client=request.app.db_client)
    conversation = (
        await conversation_model.get_conversation(project.id, conversation_id) if project else None
    )
    if conversation is None:
        return _error(status.HTTP_404_NOT_FOUND, ResponseSignal.CONVERSATION_NOT_FOUND)

    return JSONResponse(
        content={
            "conversation_id": conversation_id,
            "created_at": conversation.created_at.isoformat(),
            "messages": [_message_json(m) for m in conversation.messages],
        }
    )


@chat_router.delete("/{project_id}/{conversation_id}")
async def delete_conversation(request: Request, project_id: str, conversation_id: str):
    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    project = await project_model.get_project(project_id=project_id)
    conversation_model = await ConversationModel.create_instance(db_client=request.app.db_client)
    deleted = (
        await conversation_model.delete_conversation(project.id, conversation_id) if project else 0
    )
    if not deleted:
        return _error(status.HTTP_404_NOT_FOUND, ResponseSignal.CONVERSATION_NOT_FOUND)

    logger.info("Conversation %s deleted from project %s", conversation_id, project_id)
    return JSONResponse(content={"signal": ResponseSignal.CONVERSATION_DELETED.value})
