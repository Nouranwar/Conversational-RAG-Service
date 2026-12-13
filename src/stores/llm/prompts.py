"""The texts of the prompts, one per PromptType: change the wording here, not in the code.

Placeholders are filled by get_prompt(); the values themselves are never parsed, so a
document containing braces is safe. Every PromptType must have a text (checked on import).
"""

from models.enums.PromptEnums import PromptType

PROMPTS = {
    PromptType.SYSTEM: (
        "You are an assistant that answers questions using only the provided documents. "
        "If the documents do not contain the answer, say you do not know. "
        "Cite the documents you used with their numbers in square brackets, e.g. [1] or [2][3]."
    ),
    PromptType.HISTORY_NOTE: (
        " The earlier messages are the conversation so far: use them to understand follow-up "
        "questions, but still answer only from the documents."
    ),
    PromptType.DOCUMENT: "## Document [{index}]\n{text}",
    PromptType.ANSWER: "Question: {question}\n\nDocuments:\n{documents}\n\nAnswer:",
    PromptType.CONDENSE: (
        "Given the conversation below and a follow-up question, rewrite the follow-up question as "
        "one standalone question that can be understood without the conversation: replace pronouns "
        "and references like 'it', 'that', 'the second one' with what they refer to. Keep the "
        "language of the question. Do not answer it. If it is already standalone, return it "
        "unchanged. Return only the question.\n\n"
        "Conversation:\n{history}\n\nFollow-up question: {question}\n\nStandalone question:"
    ),
}

_missing = set(PromptType) - set(PROMPTS)
if _missing:
    raise RuntimeError(f"No text for prompt type(s): {sorted(t.name for t in _missing)}")


def get_prompt(prompt_type: PromptType, **values) -> str:
    return PROMPTS[prompt_type].format(**values)
