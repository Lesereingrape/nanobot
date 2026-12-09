from __future__ import annotations

from unittest.mock import patch

from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.providers.registry import find_by_name


def _groq_provider(default_model: str = "openai/gpt-oss-120b") -> OpenAICompatProvider:
    spec = find_by_name("groq")
    assert spec is not None
    with patch("nanobot.providers.openai_compat_provider.AsyncOpenAI"):
        return OpenAICompatProvider(
            api_key="test-key",
            default_model=default_model,
            spec=spec,
        )


def test_groq_declares_history_reasoning_stripping() -> None:
    spec = find_by_name("groq")
    assert spec is not None
    assert spec.strip_history_reasoning_content is True


def test_groq_strips_replayed_reasoning_content_from_history() -> None:
    p = _groq_provider()
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!", "reasoning_content": "written by another provider"},
        {"role": "user", "content": "follow up"},
    ]

    wire = p._sanitize_messages(history)

    assert all("reasoning_content" not in msg for msg in wire)
    assert [msg["role"] for msg in wire] == ["user", "assistant", "user"]
    assert wire[1]["content"] == "Hello!"
    # the caller's history object is not rewritten in place
    assert history[1]["reasoning_content"] == "written by another provider"


def test_groq_keeps_assistant_tool_calls_while_stripping() -> None:
    p = _groq_provider()

    wire = p._sanitize_messages([
        {"role": "user", "content": "check"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "thinking out of band",
            "tool_calls": [
                {
                    "id": "call_one",
                    "type": "function",
                    "function": {"name": "x", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_one", "content": "ok"},
    ])

    assert "reasoning_content" not in wire[1]
    assert wire[1]["tool_calls"][0]["id"] == "call_one"
    assert wire[2]["tool_call_id"] == "call_one"
