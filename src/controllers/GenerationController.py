from stores.llm.LLMEnums import CoHereEnums
from .BaseController import BaseController
from .SearchController import SearchController

SYSTEM_PROMPT = (
    "You are an assistant that answers questions using only the provided documents. "
    "If the documents do not contain the answer, say you do not know. "
    "Answer in the same language as the question."
)


class GenerationController(BaseController):

    def __init__(self, generation_client, embedding_client, vectordb_client):
        super().__init__()
        self.generation_client = generation_client
        self.search_controller = SearchController(
            embedding_client=embedding_client, vectordb_client=vectordb_client
        )

    @staticmethod
    def build_prompt(question: str, sources: list) -> str:
        # Question first: if the input is truncated, the last documents are cut, not the question.
        documents = "\n\n".join(
            f"## Document {i}\n{src['text']}" for i, src in enumerate(sources, start=1)
        )
        return f"Question: {question}\n\nDocuments:\n{documents}\n\nAnswer:"

    def answer(self, project_id: str, question: str, limit: int = 5):
        """Returns (answer, sources). `sources` is None when the project is not indexed;
        `answer` is None when the LLM call failed or nothing relevant was retrieved."""
        sources = self.search_controller.search(project_id, question, limit)
        if not sources:
            return None, sources

        chat_history = [
            self.generation_client.construct_prompt(
                prompt=SYSTEM_PROMPT, role=CoHereEnums.SYSTEM.value
            )
        ]
        answer = self.generation_client.generate_text(
            prompt=self.build_prompt(question, sources),
            chat_history=chat_history,
            max_output_tokens=None,
        )
        return answer, sources
