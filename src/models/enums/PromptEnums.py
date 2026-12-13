from enum import Enum


# The prompts the RAG pipeline sends to the LLM; their texts live in stores/llm/prompts.py
class PromptType(Enum):
    SYSTEM = "system"  # role and rules of the assistant
    HISTORY_NOTE = "history_note"  # added to SYSTEM when the conversation has earlier messages
    DOCUMENT = "document"  # one retrieved chunk inside the answer prompt
    ANSWER = "answer"  # the question plus its documents
    CONDENSE = "condense"  # rewrites a follow-up question as a standalone one
