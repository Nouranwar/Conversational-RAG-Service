from ..LLMinterface import LLMinterface
from ..LLMEnums import CoHereEnums, DocumentTypeEnums
import logging
import cohere


class CohereProvider(LLMinterface):
    def __init__(
        self,
        api_key: str,
        default_input_max_tokens: int = 1000,
        default_output_max_tokens: int = 1000,
        default_temperature: float = 0.1,
    ):
        self.api_key = api_key

        self.default_input_max_tokens = default_input_max_tokens
        self.default_output_max_tokens = default_output_max_tokens

        self.default_temperature = default_temperature

        self.embedding_model_id = None
        self.generation_model_id = None
        self.embedding_size = None

        self.client = cohere.Client(api_key=self.api_key)

        self.loggere = logging.getLogger(__name__)

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def process_text(self, text: str):
        return text[: self.default_input_max_tokens].strip()

    def generate_text(
        self,
        prompt: str,
        chat_history: list,
        max_output_tokens: int,
        temperature: float = None,
    ):

        if not self.client:
            self.loggere.error("Cohere client not initialized")
            return None
        if not self.generation_model_id:
            self.loggere.error("Generation model not set")
            return None

        max_output_tokens = (
            max_output_tokens if max_output_tokens else self.default_output_max_tokens
        )
        temperature = self.default_temperature if temperature is None else temperature

        response = self.client.chat(
            model=self.generation_model_id,
            chat_history=chat_history,
            message=self.process_text(prompt),
            temperature=temperature,
            max_tokens=max_output_tokens,
        )

        if not response or not response.text:
            self.loggere.error("No response from Cohere")
            return None
        return response.text

    def embed_text(self, text: str, document_type: str):
        if not self.client:
            self.loggere.error("Cohere client not initialized")
            return None

        if not self.embedding_model_id:
            self.loggere.error("embedding model not set")
            return None

        input_type = (
            CoHereEnums.DOCUMENT
            if document_type == DocumentTypeEnums.DOCUMENT
            else CoHereEnums.QUERY
        )

        response = self.client.embed(
            model=self.embedding_model_id,
            texts=[self.process_text(text)],
            input_type=input_type,
            embedding_types=["float"],
        )

        if not response or not response.embeddings or not response.embeddings.float_:
            self.loggere.error("Error while embedding text with Cohere")
            return None

        return response.embeddings.float_[0]

    def construct_prompt(self, prompt: str, role: str):
        return {
            "role": role,
            "text": self.process_text(prompt),
        }
