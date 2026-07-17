"""
Tests for app/ai_service.py

Covers:
- generate_article() happy path
- generate_article() with empty/whitespace topic
- generate_article() propagates LLM errors
- Module-level object construction (PromptTemplate, OpenAI, LLMChain)

The upgraded package under test: langchain 0.0.350 → 1.3.14 (MAJOR bump).
All LLM / chain objects are mocked so no real API calls are made.
"""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch, PropertyMock

import pytest


# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_ai_service_module():
    """
    Ensure app.ai_service is re-imported fresh for tests that reload it,
    and that the original module is restored afterwards.
    """
    # Store original reference if already imported
    original = sys.modules.pop("app.ai_service", None)
    yield
    # Restore
    if original is not None:
        sys.modules["app.ai_service"] = original
    else:
        sys.modules.pop("app.ai_service", None)


def _make_mock_chain(return_value="Generated text about topic."):
    """Return a mock LLMChain whose .run() returns *return_value*."""
    mock_chain = MagicMock()
    mock_chain.run.return_value = return_value
    return mock_chain


# ---------------------------------------------------------------------------
# Tests that patch at the *usage* site (app.ai_service)
# ---------------------------------------------------------------------------

class TestGenerateArticle:
    """Tests for the generate_article() function."""

    def _import_with_mocks(self, mock_chain_instance):
        """
        Patch langchain symbols used at module import time and return the
        freshly imported ai_service module.
        """
        mock_prompt_cls = MagicMock()
        mock_prompt_instance = MagicMock()
        mock_prompt_cls.return_value = mock_prompt_instance

        mock_llm_cls = MagicMock()
        mock_llm_instance = MagicMock()
        mock_llm_cls.return_value = mock_llm_instance

        mock_chain_cls = MagicMock()
        mock_chain_cls.return_value = mock_chain_instance

        with patch.dict("sys.modules", {
            "langchain": MagicMock(OpenAI=mock_llm_cls, LLMChain=mock_chain_cls),
            "langchain.prompts": MagicMock(PromptTemplate=mock_prompt_cls),
        }):
            import app.ai_service as ai_service
            return ai_service, mock_prompt_cls, mock_llm_cls, mock_chain_cls

    # ------------------------------------------------------------------
    # Happy-path tests
    # ------------------------------------------------------------------

    def test_generate_article_returns_string(self):
        """generate_article() should return the string produced by chain.run()."""
        expected = "A fascinating paragraph about Python."
        mock_chain = _make_mock_chain(expected)
        ai_service, _, _, _ = self._import_with_mocks(mock_chain)

        result = ai_service.generate_article("Python")

        assert result == expected

    def test_generate_article_calls_chain_run_with_topic(self):
        """chain.run() must be called with the exact topic string."""
        mock_chain = _make_mock_chain("some text")
        ai_service, _, _, _ = self._import_with_mocks(mock_chain)

        ai_service.generate_article("climate change")

        mock_chain.run.assert_called_once_with("climate change")

    def test_generate_article_different_topics(self):
        """generate_article() should pass through whatever topic is given."""
        topics = ["space exploration", "medieval history", "quantum computing"]
        for topic in topics:
            mock_chain = _make_mock_chain(f"Text about {topic}.")
            ai_service, _, _, _ = self._import_with_mocks(mock_chain)

            result = ai_service.generate_article(topic)

            assert topic in result or result == f"Text about {topic}."
            mock_chain.run.assert_called_once_with(topic)

    def test_generate_article_empty_topic(self):
        """generate_article() with an empty string should still call chain.run('')."""
        mock_chain = _make_mock_chain("")
        ai_service, _, _, _ = self._import_with_mocks(mock_chain)

        result = ai_service.generate_article("")

        mock_chain.run.assert_called_once_with("")
        assert result == ""

    def test_generate_article_whitespace_topic(self):
        """generate_article() with whitespace-only topic should forward it unchanged."""
        mock_chain = _make_mock_chain("   ")
        ai_service, _, _, _ = self._import_with_mocks(mock_chain)

        result = ai_service.generate_article("   ")

        mock_chain.run.assert_called_once_with("   ")

    # ------------------------------------------------------------------
    # Error / edge-case tests
    # ------------------------------------------------------------------

    def test_generate_article_propagates_llm_exception(self):
        """If chain.run() raises, generate_article() should propagate it."""
        mock_chain = _make_mock_chain()
        mock_chain.run.side_effect = RuntimeError("LLM API unavailable")
        ai_service, _, _, _ = self._import_with_mocks(mock_chain)

        with pytest.raises(RuntimeError, match="LLM API unavailable"):
            ai_service.generate_article("anything")

    def test_generate_article_propagates_value_error(self):
        """ValueError from chain.run() should surface to the caller."""
        mock_chain = _make_mock_chain()
        mock_chain.run.side_effect = ValueError("Invalid input")
        ai_service, _, _, _ = self._import_with_mocks(mock_chain)

        with pytest.raises(ValueError, match="Invalid input"):
            ai_service.generate_article("test")

    def test_generate_article_returns_multiline_string(self):
        """generate_article() should handle and return multi-line responses."""
        long_text = "Line one.\nLine two.\nLine three."
        mock_chain = _make_mock_chain(long_text)
        ai_service, _, _, _ = self._import_with_mocks(mock_chain)

        result = ai_service.generate_article("poetry")

        assert result == long_text

    # ------------------------------------------------------------------
    # Module-level construction tests (langchain API surface)
    # ------------------------------------------------------------------

    def test_prompt_template_constructed_with_correct_args(self):
        """PromptTemplate must be built with 'topic' input variable and correct template."""
        mock_chain = _make_mock_chain()
        _, mock_prompt_cls, _, _ = self._import_with_mocks(mock_chain)

        mock_prompt_cls.assert_called_once()
        call_kwargs = mock_prompt_cls.call_args.kwargs
        assert "topic" in call_kwargs.get("input_variables", [])
        assert "{topic}" in call_kwargs.get("template", "")

    def test_openai_llm_constructed_with_temperature(self):
        """OpenAI LLM must be instantiated with temperature=0.7."""
        mock_chain = _make_mock_chain()
        _, _, mock_llm_cls, _ = self._import_with_mocks(mock_chain)

        mock_llm_cls.assert_called_once()
        call_kwargs = mock_llm_cls.call_args.kwargs
        assert call_kwargs.get("temperature") == 0.7

    def test_llm_chain_constructed_with_llm_and_prompt(self):
        """LLMChain must receive the llm and prompt keyword arguments."""
        mock_chain = _make_mock_chain()
        _, mock_prompt_cls, mock_llm_cls, mock_chain_cls = self._import_with_mocks(mock_chain)

        mock_chain_cls.assert_called_once()
        call_kwargs = mock_chain_cls.call_args.kwargs
        assert "llm" in call_kwargs
        assert "prompt" in call_kwargs


class TestGenerateArticleIntegrationStyle:
    """
    Lightweight 'integration-style' tests that patch chain at the attribute
    level on an already-imported module, simulating patching post-import.
    """

    @pytest.fixture()
    def ai_service_module(self):
        """
        Import ai_service with all langchain dependencies stubbed out,
        and return the module alongside its mock chain.
        """
        mock_chain = MagicMock()
        mock_chain.run.return_value = "default output"

        mock_prompt_cls = MagicMock()
        mock_llm_cls = MagicMock()
        mock_chain_cls = MagicMock(return_value=mock_chain)

        with patch.dict("sys.modules", {
            "langchain": MagicMock(OpenAI=mock_llm_cls, LLMChain=mock_chain_cls),
            "langchain.prompts": MagicMock(PromptTemplate=mock_prompt_cls),
        }):
            import app.ai_service as ai_mod
            yield ai_mod, mock_chain

    def test_patching_chain_run_directly(self, ai_service_module):
        """Patch chain.run directly on the module to verify delegation."""
        ai_mod, mock_chain = ai_service_module
        mock_chain.run.return_value = "patched result"

        result = ai_mod.generate_article("history")

        assert result == "patched result"

    def test_multiple_calls_each_forwarded(self, ai_service_module):
        """Multiple calls to generate_article() each forward to chain.run()."""
        ai_mod, mock_chain = ai_service_module
        mock_chain.run.side_effect = ["first", "second", "third"]

        results = [ai_mod.generate_article(t) for t in ["a", "b", "c"]]

        assert results == ["first", "second", "third"]
        assert mock_chain.run.call_count == 3
