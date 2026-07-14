"""
Tests for app/ai_service.py

Covers:
- generate_article() happy path
- generate_article() with edge-case inputs (empty string, long string, special chars)
- LLMChain.run() error propagation
- Module-level object construction (PromptTemplate, LLMChain) is valid
- Exercises the langchain APIs as used in the source (OpenAI, LLMChain, PromptTemplate)
"""

import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

FAKE_ARTICLE = "This is a generated paragraph about the requested topic."


# ---------------------------------------------------------------------------
# Tests for generate_article()
# ---------------------------------------------------------------------------


class TestGenerateArticle:
    """Tests for app.ai_service.generate_article"""

    @patch("app.ai_service.chain")
    def test_returns_string_on_success(self, mock_chain):
        """generate_article should return the string produced by chain.run()."""
        mock_chain.run.return_value = FAKE_ARTICLE

        from app.ai_service import generate_article

        result = generate_article("Python programming")

        assert isinstance(result, str)
        assert result == FAKE_ARTICLE

    @patch("app.ai_service.chain")
    def test_passes_topic_to_chain(self, mock_chain):
        """generate_article must forward the topic argument to chain.run()."""
        mock_chain.run.return_value = FAKE_ARTICLE

        from app.ai_service import generate_article

        topic = "machine learning"
        generate_article(topic)

        mock_chain.run.assert_called_once_with(topic)

    @patch("app.ai_service.chain")
    def test_empty_topic(self, mock_chain):
        """generate_article should handle an empty topic string without error."""
        mock_chain.run.return_value = ""

        from app.ai_service import generate_article

        result = generate_article("")

        mock_chain.run.assert_called_once_with("")
        assert result == ""

    @patch("app.ai_service.chain")
    def test_special_characters_in_topic(self, mock_chain):
        """generate_article should handle topics with special characters."""
        mock_chain.run.return_value = FAKE_ARTICLE

        from app.ai_service import generate_article

        topic = "C++ & Python: <hello world>"
        result = generate_article(topic)

        mock_chain.run.assert_called_once_with(topic)
        assert result == FAKE_ARTICLE

    @patch("app.ai_service.chain")
    def test_long_topic_string(self, mock_chain):
        """generate_article should handle an unusually long topic string."""
        long_topic = "a" * 1000
        mock_chain.run.return_value = FAKE_ARTICLE

        from app.ai_service import generate_article

        result = generate_article(long_topic)

        mock_chain.run.assert_called_once_with(long_topic)
        assert result == FAKE_ARTICLE

    @patch("app.ai_service.chain")
    def test_propagates_exception_from_chain(self, mock_chain):
        """generate_article must propagate exceptions raised by chain.run()."""
        mock_chain.run.side_effect = RuntimeError("LLM API error")

        from app.ai_service import generate_article

        with pytest.raises(RuntimeError, match="LLM API error"):
            generate_article("anything")

    @patch("app.ai_service.chain")
    def test_propagates_value_error_from_chain(self, mock_chain):
        """generate_article must propagate ValueError raised by chain.run()."""
        mock_chain.run.side_effect = ValueError("Invalid response format")

        from app.ai_service import generate_article

        with pytest.raises(ValueError, match="Invalid response format"):
            generate_article("broken topic")

    @patch("app.ai_service.chain")
    def test_return_value_not_modified(self, mock_chain):
        """generate_article should return chain.run() result unchanged."""
        expected = "  leading and trailing spaces  "
        mock_chain.run.return_value = expected

        from app.ai_service import generate_article

        result = generate_article("spaces")
        assert result == expected


# ---------------------------------------------------------------------------
# Tests for module-level LangChain object construction
# ---------------------------------------------------------------------------


class TestModuleLevelObjects:
    """Verify that the module-level langchain objects are configured correctly."""

    def test_prompt_template_input_variables(self):
        """PromptTemplate must declare 'topic' as its only input variable."""
        from app.ai_service import prompt

        assert "topic" in prompt.input_variables

    def test_prompt_template_format(self):
        """PromptTemplate must produce the expected string when formatted."""
        from app.ai_service import prompt

        formatted = prompt.format(topic="climate change")
        assert "climate change" in formatted

    def test_prompt_template_has_correct_template_text(self):
        """PromptTemplate template string must reference {topic}."""
        from app.ai_service import prompt

        assert "{topic}" in prompt.template

    def test_chain_is_llm_chain_instance(self):
        """The module-level chain must be an LLMChain (or compatible) instance."""
        # Import lazily to respect any patching at collection time
        from langchain import LLMChain
        from app.ai_service import chain

        assert isinstance(chain, LLMChain)

    def test_chain_has_prompt_attribute(self):
        """The module-level chain must expose a prompt attribute."""
        from app.ai_service import chain, prompt

        assert chain.prompt is prompt

    def test_llm_is_openai_instance(self):
        """The module-level llm must be an OpenAI instance."""
        from langchain import OpenAI
        from app.ai_service import llm

        assert isinstance(llm, OpenAI)


# ---------------------------------------------------------------------------
# Integration-style test: PromptTemplate + LLMChain wiring (fully mocked)
# ---------------------------------------------------------------------------


class TestLangChainWiring:
    """Verify the prompt→chain→LLM wiring using fine-grained mocks."""

    def test_chain_run_called_with_correct_topic(self):
        """Ensure chain.run receives the topic string directly (not a dict)."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = "mocked result"
            from app.ai_service import generate_article

            generate_article("space exploration")

        # LLMChain.run accepts positional string OR keyword dict;
        # the source calls chain.run(topic) — positional string.
        args, kwargs = mock_chain.run.call_args
        assert "space exploration" in args or kwargs.get("topic") == "space exploration"

    def test_multiple_calls_are_independent(self):
        """Each call to generate_article should be independent."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.side_effect = ["Result 1", "Result 2"]
            from app.ai_service import generate_article

            r1 = generate_article("topic one")
            r2 = generate_article("topic two")

        assert r1 == "Result 1"
        assert r2 == "Result 2"
        assert mock_chain.run.call_count == 2
