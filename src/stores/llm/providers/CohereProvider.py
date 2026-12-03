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

        self.client = cohere.ClientV2(api_key=self.api_key)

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

        # ClientV2 takes a single `messages` list: history first, then the new user turn
        messages = list(chat_history or [])
        messages.append(self.construct_prompt(prompt=prompt, role=CoHereEnums.USER.value))

        response = self.client.chat(
            model=self.generation_model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_output_tokens,
        )

        response_text = None

        for content_item in response.message.content:
            if content_item.type == "text":
                response_text = content_item.text
                break
        if not response_text:
            self.loggere.error(
                "No text response from Cohere. Finish reason: %s",
                response.finish_reason
            )
            return None
        return response_text.strip()

    def embed_text(self, text: str, document_type: str):
        if not self.client:
            self.loggere.error("Cohere client not initialized")
            return None

        if not self.embedding_model_id:
            self.loggere.error("embedding model not set")
            return None

        input_type = (
            CoHereEnums.DOCUMENT.value
            if document_type in (DocumentTypeEnums.DOCUMENT, DocumentTypeEnums.DOCUMENT.value)
            else CoHereEnums.QUERY.value
        )

        response = self.client.embed(
            model=self.embedding_model_id,
            texts=[self.process_text(text)],
            input_type=input_type,
            output_dimension=self.embedding_size,
            embedding_types=["float"],
        )

        if not response or not response.embeddings or not response.embeddings.float_:
            self.loggere.error("Error while embedding text with Cohere")
            return None

        return response.embeddings.float_[0]

    def construct_prompt(self, prompt: str, role: str):
        return {
            "role": role,
            "content": self.process_text(prompt),
        }
