"""Fast checks that need no Mongo, Qdrant or Cohere. They catch broken imports, missing
prompt texts and invalid message data before anything is built or published."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from controllers.GenerationController import GenerationController
from models.db_schemes import Message
from models.enums.PromptEnums import PromptType
from stores.llm.prompts import PROMPTS


def test_app_starts_and_welcome_route_answers():
    from main import app  # fails on any broken import in the project

    # no `with`: the lifespan (Mongo, Qdrant, Cohere) is not started
    response = TestClient(app).get("/api/v1/")
    assert response.status_code == 200
    assert set(response.json()) == {"app_name", "app_version"}


def test_every_prompt_type_has_a_text():
    assert set(PROMPTS) == set(PromptType)


def test_answer_prompt_keeps_braces_of_questions_and_documents():
    prompt = GenerationController.build_prompt("What is {x}?", [{"text": "a {y} b"}])
    assert "What is {x}?" in prompt
    assert "## Document [1]\na {y} b" in prompt


def test_history_note_is_only_added_with_history():
    without = GenerationController.system_prompt(False)
    with_history = GenerationController.system_prompt(True)
    assert with_history.startswith(without)
    assert len(with_history) > len(without)


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_message_accepts_known_roles(role):
    assert Message(role=role, content="hi").role == role


@pytest.mark.parametrize(
    "bad",
    [
        {"role": "system", "content": "x"},
        {"role": "user"},
        {"role": "user", "content": 5},
        {"role": "user", "content": "x", "sources": "no"},
    ],
)
def test_message_rejects_invalid_data(bad):
    with pytest.raises(ValidationError):
        Message(**bad)
