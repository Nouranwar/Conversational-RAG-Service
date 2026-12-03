from .providers.CohereProvider import CohereProvider
from .LLMEnums import LLMEnums
import logging


class LLMFactory:
    def __init__(self, config: dict):
        self.config = config

    def create(self, provider: str):
        if provider.lower() == LLMEnums.COHERE.value:
            return CohereProvider(
                api_key=self.config.COHERE_API_KEY,
                default_input_max_tokens=self.config.DEFAULT_INPUT_MAX_TOKENS,
                default_output_max_tokens=self.config.DEFAULT_OUTPUT_MAX_TOKENS,
                default_temperature=self.config.DEFAULT_TEMPERATURE,
            )
        else:
            logging.error(f"LLM provider {provider} not supported")
