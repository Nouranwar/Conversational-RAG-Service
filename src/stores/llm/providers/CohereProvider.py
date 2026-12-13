from ..LLMinterface import LLMinterface
from models.enums.LLMEnums import CoHereEnums, DocumentTypeEnums
import logging
import time
import cohere


class CohereProvider(LLMinterface):
    MAX_TEXTS_PER_REQUEST = 96  # Cohere embed limit

    def __init__(
        self,
        api_key: str,
        default_output_max_tokens: int = 1000,
        default_temperature: float = 0.1,
    ):
        self.api_key = api_key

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

    def count_tokens(self, text: str) -> int:
        # The SDK tokenizes locally (it downloads the model's tokenizer once and caches it),
        # so this is exact and costs no API call per text.
        try:
            return len(
                self.client.tokenize(text=text, model=self.generation_model_id).tokens
            )
        except Exception:
            # len(text) can only over-estimate, so callers stay under their limit
            self.loggere.warning(
                "Tokenizer unavailable, falling back to the character count",
                exc_info=True,
            )
            return len(text)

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

        started = time.perf_counter()
        response = self.client.chat(
            model=self.generation_model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_output_tokens,
        )

        usage = getattr(getattr(response, "usage", None), "tokens", None)
        self.loggere.info(
            "Cohere chat: model=%s input_tokens=%s output_tokens=%s finish_reason=%s (%.2fs)",
            self.generation_model_id,
            getattr(usage, "input_tokens", None),
            getattr(usage, "output_tokens", None),
            response.finish_reason,
            time.perf_counter() - started,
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
        vectors = self.embed_texts([text], document_type)
        return vectors[0] if vectors else None

    def embed_texts(self, texts: list, document_type: str):
        """One Cohere request for all `texts`; more than the API's limit of 96 per request
        are split into as few requests as possible. Returns the vectors in the same order,
        or None if a request failed."""
        if len(texts) > self.MAX_TEXTS_PER_REQUEST:
            vectors = []
            for i in range(0, len(texts), self.MAX_TEXTS_PER_REQUEST):
                part = self.embed_texts(texts[i : i + self.MAX_TEXTS_PER_REQUEST], document_type)
                if part is None:
                    return None
                vectors.extend(part)
            return vectors

        if not self.client:
            self.loggere.error("Cohere client not initialized")
            return None

        if not self.embedding_model_id:
            self.loggere.error("embedding model not set")
            return None

        if not texts:
            return []

        input_type = (
            CoHereEnums.DOCUMENT.value
            if document_type in (DocumentTypeEnums.DOCUMENT, DocumentTypeEnums.DOCUMENT.value)
            else CoHereEnums.QUERY.value
        )

        started = time.perf_counter()
        response = self.client.embed(
            model=self.embedding_model_id,
            texts=[text.strip() for text in texts],
            input_type=input_type,
            output_dimension=self.embedding_size,
            embedding_types=["float"],
            truncate="END",  # the model cuts over-long input itself, in tokens
        )
        self.loggere.debug(
            "Cohere embed: model=%s input_type=%s texts=%s characters=%s (%.2fs)",
            self.embedding_model_id,
            input_type,
            len(texts),
            sum(len(text) for text in texts),
            time.perf_counter() - started,
        )

        vectors = response.embeddings.float_ if response and response.embeddings else None
        if not vectors or len(vectors) != len(texts):
            self.loggere.error(
                "Error while embedding %s texts with Cohere (got %s vectors)",
                len(texts),
                len(vectors) if vectors else 0,
            )
            return None

        return vectors

    def construct_prompt(self, prompt: str, role: str):
        return {
            "role": role,
            "content": prompt.strip(),
        }
