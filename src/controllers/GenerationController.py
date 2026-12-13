import logging
import re
import time

from models.enums.PromptEnums import PromptType
from models.enums.LLMEnums import CoHereEnums
from stores.llm.prompts import get_prompt
from .BaseController import BaseController
from .SearchController import SearchController

CONDENSE_MAX_TOKENS = 200

logger = logging.getLogger(__name__)

# the [n] markers of an old answer point at that turn's documents, not at the new ones
_CITATIONS = re.compile(r"(?:\s*\[\d+\])+")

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
            get_prompt(PromptType.DOCUMENT, index=i, text=src["text"])
            for i, src in enumerate(sources, start=1)
        )
        return get_prompt(PromptType.ANSWER, question=question, documents=documents)

    @staticmethod
    def system_prompt(with_history: bool) -> str:
        text = get_prompt(PromptType.SYSTEM)
        return (text + get_prompt(PromptType.HISTORY_NOTE)) if with_history else text

    def fit_to_input_limit(self, question: str, chunks: list, history: list = ()):
        """Keep what fits DEFAULT_INPUT_MAX_TOKENS (system prompt included). The oldest
        conversation messages go first (in question/answer pairs), then the least relevant
        chunks, whole: the documents are what the answer is grounded on.
        Returns (chunks_used, history_used, prompt); prompt is None when even a single
        chunk does not fit."""
        used, kept = list(chunks), list(history)
        system_prompt = self.system_prompt(with_history=bool(history))
        prompt = self.build_prompt(question, used)

        max_tokens = self.app_settings.DEFAULT_INPUT_MAX_TOKENS
        if not max_tokens:  # no limit configured
            return used, kept, prompt

        count = self.generation_client.count_tokens
        fixed = count(system_prompt)
        history_tokens = [count(m.content) for m in kept]
        prompt_tokens = count(prompt)
        while fixed + sum(history_tokens) + prompt_tokens > max_tokens:
            if kept:
                del kept[:2], history_tokens[:2]
                continue
            if len(used) == 1:
                logger.error(
                    "Question plus the best chunk exceed DEFAULT_INPUT_MAX_TOKENS=%s",
                    max_tokens,
                )
                return chunks, kept, None
            used.pop()
            prompt = self.build_prompt(question, used)
            prompt_tokens = count(prompt)

        if len(kept) < len(history):
            logger.warning(
                "Input limit of %s tokens: using the last %s of %s history messages",
                max_tokens, len(kept), len(history),
            )
        if len(used) < len(chunks):
            logger.warning(
                "Input limit of %s tokens: using %s of %s retrieved chunks",
                max_tokens,
                len(used),
                len(chunks),
            )
        return used, kept, prompt

    def condense_question(self, question: str, history: list):
        """The follow-up question rewritten so it stands on its own, for the retrieval (a
        search for "and how fast is it?" finds nothing). None when the rewrite failed: the
        caller then searches with the question as asked."""
        transcript = "\n".join(
            f"{'User' if m.role == 'user' else 'Assistant'}: "
            f"{_CITATIONS.sub('', m.content).strip()}"
            for m in history
        )
        rewritten = self.generation_client.generate_text(
            prompt=get_prompt(PromptType.CONDENSE, history=transcript, question=question),
            chat_history=[],
            max_output_tokens=CONDENSE_MAX_TOKENS,
            temperature=0.0,
        )
        if not rewritten:  # the generation client logged the cause
            logger.warning("Question rewrite failed: searching with the question as asked")
            return None
        return rewritten.strip()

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
        """A single question, no memory. Returns (answer, chunks); see chat()."""
        answer, chunks, _ = self.chat(project_id, question, limit)
        return answer, chunks

    def chat(self, project_id: str, question: str, limit: int = 5, history: list = None):
        """Answer a question in the context of the conversation so far.

        history: earlier messages (Message), oldest first, in question/answer pairs.
        With history, the question is first rewritten as a standalone question (that is what
        the search uses), then the answer is generated with the history as the earlier turns.

        Returns (answer, chunks, standalone_question). `chunks` are the ones that went into
        the prompt, or None when the project is not indexed; `answer` is None when the LLM call
        failed, nothing relevant was retrieved, or the input limit left no room for a chunk;
        `standalone_question` is None without history, or when the rewrite failed."""
        started = time.perf_counter()
        history = list(history or [])
        logger.info(
            "Question for project %s (%s characters, limit=%s, history=%s messages)",
            project_id, len(question), limit, len(history),
        )
        standalone = self.condense_question(question, history) if history else None

        chunks = self.search_controller.search(project_id, standalone or question, limit)
        if not chunks:
            if chunks is not None:  # None: the search already logged why
                logger.warning("No chunk retrieved for project %s: nothing to answer from", project_id)
            return None, chunks, standalone

        system_prompt = self.system_prompt(with_history=bool(history))
        chunks, history, prompt = self.fit_to_input_limit(question, chunks, history)
        if prompt is None:
            return None, chunks, standalone
        logger.debug("Prompt: %s chunks, %s characters", len(chunks), len(prompt))

        construct = self.generation_client.construct_prompt
        chat_history = [construct(prompt=system_prompt, role=CoHereEnums.SYSTEM.value)] + [
            construct(prompt=_CITATIONS.sub("", m.content).strip(), role=m.role)
            for m in history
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
        return answer, chunks, standalone
