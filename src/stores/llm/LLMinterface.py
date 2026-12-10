from abc import ABC, abstractmethod


class LLMinterface(ABC):

    @abstractmethod
    def set_generation_model(self, model_id: str):
        pass

    @abstractmethod
    def set_embedding_model(self, model_id: str, embedding_size: int):
        pass

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        chat_history: list,
        max_output_tokens: int,
        temperature: float = None,
    ):
        pass

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Number of tokens `text` takes for the generation model."""
        pass

    @abstractmethod
    def embed_text(self, text: str, document_type: str):
        pass

    @abstractmethod
    def embed_texts(self, texts: list, document_type: str):
        """Embed several texts in ONE request. Returns their vectors in the same order,
        or None when the request failed."""
        pass

    @abstractmethod
    def construct_prompt(self, prompt: str, role: str):
        pass
