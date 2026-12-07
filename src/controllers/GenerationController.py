import logging
import re
import time

from stores.llm.LLMEnums import CoHereEnums
from .BaseController import BaseController
from .SearchController import SearchController

SYSTEM_PROMPT = (
    "You are an assistant that answers questions using only the provided documents. "
    "If the documents do not contain the answer, say you do not know. "
    "Cite the documents you used with their numbers in square brackets, e.g. [1] or [2][3]."
)

logger = logging.getLogger(__name__)

# uploaded files are stored as "<12 random chars>_<original name>"
_UPLOAD_PREFIX = re.compile(r"^[a-z0-9]{12}_")


class GenerationController(BaseController):

    def __init__(self, generation_client, embedding_client, vectordb_client):
        super().__init__()
        self.generation_client = generation_client
        self.search_controller = SearchController(
            embedding_client=embedding_client, vectordb_client=vectordb_client
        )

    @staticmethod
    def build_prompt(question: str, sources: list) -> str:
        # Question first, then the documents best-ranked first (see fit_to_input_limit).
        documents = "\n\n".join(
            f"## Document [{i}]\n{src['text']}" for i, src in enumerate(sources, start=1)
        )
        return f"Question: {question}\n\nDocuments:\n{documents}\n\nAnswer:"

    def fit_to_input_limit(self, question: str, chunks: list):
        """Keep the best-ranked chunks whose prompt fits DEFAULT_INPUT_MAX_TOKENS
        (system prompt included). Chunks arrive ordered by score, so the least relevant
        ones are dropped first, whole. Returns (chunks_used, prompt), or (chunks, None)
        when even a single chunk does not fit."""
        used = list(chunks)
        prompt = self.build_prompt(question, used)

        max_tokens = self.app_settings.DEFAULT_INPUT_MAX_TOKENS
        if not max_tokens:  # no limit configured
            return used, prompt

        count = self.generation_client.count_tokens
        system_tokens = count(SYSTEM_PROMPT)
        while system_tokens + count(prompt) > max_tokens:
            if len(used) == 1:
                logger.error(
                    "Question plus the best chunk exceed DEFAULT_INPUT_MAX_TOKENS=%s",
                    max_tokens,
                )
                return chunks, None
            used.pop()
            prompt = self.build_prompt(question, used)

        if len(used) < len(chunks):
            logger.warning(
                "Input limit of %s tokens: using %s of %s retrieved chunks",
                max_tokens,
                len(used),
                len(chunks),
            )
        return used, prompt

    def format_sources(self, chunks: list) -> list:
        """Short citations for API clients: no server paths, no PDF producer/author noise.
        Numbering matches the [n] markers the model was asked to use."""
        snippet_length = self.app_settings.SOURCE_SNIPPET_LENGTH
        citations = []
        for i, chunk in enumerate(chunks, start=1):
            meta = chunk.get("metadata") or {}
            path = meta.get("source") or meta.get("file_path") or ""
            file_name = _UPLOAD_PREFIX.sub("", re.split(r"[\\/]", path)[-1]) or None
            page = meta.get("page")
            text = (chunk.get("text") or "").strip()
            citations.append(
                {
                    "index": i,
                    "chunk_id": meta.get("chunk_id"),
                    "file_name": file_name,
                    "page": page + 1 if isinstance(page, int) else None,  # loader is 0-based
                    "score": round(chunk["score"], 4),
                    "snippet": text[:snippet_length]
                    + ("…" if len(text) > snippet_length else ""),
                }
            )
        return citations

    def answer(self, project_id: str, question: str, limit: int = 5):
        """Returns (answer, chunks). `chunks` are the ones that went into the prompt, or None
        when the project is not indexed; `answer` is None when the LLM call failed, nothing
        relevant was retrieved, or the input limit left no room for a chunk."""
        started = time.perf_counter()
        logger.info(
            "Question for project %s (%s characters, limit=%s)", project_id, len(question), limit
        )
        chunks = self.search_controller.search(project_id, question, limit)
        if not chunks:
            if chunks is not None:  # None: the search already logged why
                logger.warning("No chunk retrieved for project %s: nothing to answer from", project_id)
            return None, chunks

        chunks, prompt = self.fit_to_input_limit(question, chunks)
        if prompt is None:
            return None, chunks
        logger.debug("Prompt: %s chunks, %s characters", len(chunks), len(prompt))

        chat_history = [
            self.generation_client.construct_prompt(
                prompt=SYSTEM_PROMPT, role=CoHereEnums.SYSTEM.value
            )
        ]
        answer = self.generation_client.generate_text(
            prompt=prompt,
            chat_history=chat_history,
            max_output_tokens=None,
        )
        if answer:  # when empty, the generation client logged the cause
            logger.info(
                "Answered project %s from %s chunks (%.2fs)",
                project_id,
                len(chunks),
                time.perf_counter() - started,
            )
        return answer, chunks
