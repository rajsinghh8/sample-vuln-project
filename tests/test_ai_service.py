"""
Tests for app/ai_service.py

Covers:
- generate_article() happy path
- generate_article() error / edge cases
- Correct wiring of PromptTemplate, LLMChain and OpenAI as used after the
  langchain 0.0.350 → 1.3.14 major-version bump.

All LangChain objects (OpenAI LLM, LLMChain) are fully mocked so that no
real network calls or API keys are required.
"""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch, PropertyMock

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reload_ai_service():
    """Re-import app.ai_service with a clean module state so that
    module-level objects (llm, chain, prompt) can be controlled per test."""
    if "app.ai_service" in sys.modules:
        del sys.modules["app.ai_service"]
    return importlib.import_module("app.ai_service")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_openai_cls():
    """Patch the OpenAI class used inside app.ai_service."""
    with patch("app.ai_service.OpenAI", autospec=False) as mock_cls:
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance
        yield mock_cls, mock_instance


@pytest.fixture()
def mock_llm_chain_cls():
    """Patch the LLMChain class used inside app.ai_service."""
    with patch("app.ai_service.LLMChain", autospec=False) as mock_cls:
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance
        yield mock_cls, mock_instance


# ---------------------------------------------------------------------------
# PromptTemplate unit tests
# ---------------------------------------------------------------------------

class TestPromptTemplate:
    def test_prompt_format(self):
        """PromptTemplate should interpolate {topic} correctly."""
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        result = pt.format(topic="space exploration")
        assert "space exploration" in result
        assert "Write a short paragraph about" in result

    def test_prompt_input_variables(self):
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        assert "topic" in pt.input_variables

    def test_prompt_missing_variable_raises(self):
        """Formatting without required variable should raise."""
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        with pytest.raises((KeyError, Exception)):
            pt.format()  # missing 'topic'

    def test_prompt_template_string(self):
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        assert "{topic}" in pt.template


# ---------------------------------------------------------------------------
# generate_article() tests
# ---------------------------------------------------------------------------

class TestGenerateArticle:
    def test_generate_article_returns_string(self):
        """generate_article should return whatever chain.run returns."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = "AI is transforming the world."
            from app.ai_service import generate_article

            result = generate_article("artificial intelligence")
            assert isinstance(result, str)
            assert result == "AI is transforming the world."

    def test_generate_article_calls_chain_run_with_topic(self):
        """chain.run must be called with exactly the topic passed in."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = "Some generated text."
            from app.ai_service import generate_article

            generate_article("climate change")
            mock_chain.run.assert_called_once_with("climate change")

    def test_generate_article_empty_topic(self):
        """Empty string topic should still be forwarded to chain.run."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = ""
            from app.ai_service import generate_article

            result = generate_article("")
            mock_chain.run.assert_called_once_with("")
            assert result == ""

    def test_generate_article_propagates_llm_exception(self):
        """If chain.run raises, generate_article should propagate it."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.side_effect = RuntimeError("LLM API error")
            from app.ai_service import generate_article

            with pytest.raises(RuntimeError, match="LLM API error"):
                generate_article("quantum physics")

    def test_generate_article_whitespace_topic(self):
        """Whitespace-only topics should be passed through unchanged."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = "Some text."
            from app.ai_service import generate_article

            generate_article("   ")
            mock_chain.run.assert_called_once_with("   ")

    def test_generate_article_long_topic(self):
        """Very long topic strings should not cause issues."""
        with patch("app.ai_service.chain") as mock_chain:
            long_topic = "a" * 1000
            mock_chain.run.return_value = "Generated for long topic."
            from app.ai_service import generate_article

            result = generate_article(long_topic)
            mock_chain.run.assert_called_once_with(long_topic)
            assert result == "Generated for long topic."

    def test_generate_article_special_characters(self):
        """Topics with special characters should work fine."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = "Special chars handled."
            from app.ai_service import generate_article

            result = generate_article("café & résumé — 日本語")
            mock_chain.run.assert_called_once_with("café & résumé — 日本語")
            assert result == "Special chars handled."

    def test_generate_article_multiline_response(self):
        """Multiline LLM responses should be returned as-is."""
        with patch("app.ai_service.chain") as mock_chain:
            multiline = "Line one.\nLine two.\nLine three."
            mock_chain.run.return_value = multiline
            from app.ai_service import generate_article

            result = generate_article("poetry")
            assert result == multiline


# ---------------------------------------------------------------------------
# Module-level wiring tests (LLMChain constructed with correct objects)
# ---------------------------------------------------------------------------

class TestModuleLevelWiring:
    def test_llm_chain_instantiated_with_llm_and_prompt(self):
        """LLMChain must be constructed with an OpenAI instance and a
        PromptTemplate that has the correct template string."""
        captured = {}

        with patch("app.ai_service.OpenAI") as mock_openai_cls, \
             patch("app.ai_service.LLMChain") as mock_chain_cls:

            fake_llm = MagicMock()
            mock_openai_cls.return_value = fake_llm
            fake_chain = MagicMock()
            mock_chain_cls.return_value = fake_chain

            # Capture kwargs at LLMChain construction time
            def capture_chain(*args, **kwargs):
                captured.update(kwargs)
                return fake_chain

            mock_chain_cls.side_effect = capture_chain

            _reload_ai_service()

        assert "llm" in captured, "LLMChain must receive an 'llm' kwarg"
        assert "prompt" in captured, "LLMChain must receive a 'prompt' kwarg"
        assert captured["llm"] is fake_llm

    def test_openai_constructed_with_temperature(self):
        """OpenAI LLM should be constructed with temperature=0.7."""
        with patch("app.ai_service.OpenAI") as mock_openai_cls, \
             patch("app.ai_service.LLMChain"):

            _reload_ai_service()
            _, kwargs = mock_openai_cls.call_args
            assert kwargs.get("temperature") == 0.7

    def test_chain_is_llmchain_instance(self):
        """The module-level `chain` object should be what LLMChain returns."""
        sentinel = MagicMock(name="sentinel_chain")

        with patch("app.ai_service.OpenAI"), \
             patch("app.ai_service.LLMChain", return_value=sentinel):

            module = _reload_ai_service()
            assert module.chain is sentinel
