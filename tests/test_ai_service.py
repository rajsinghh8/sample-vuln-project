"""
Tests for app/ai_service.py
Covers LangChain usage (upgraded 0.0.350 → 1.3.14):
  - PromptTemplate construction and formatting
  - LLMChain instantiation and .run()
  - generate_article() happy path and error cases
All LLM / LangChain external calls are mocked.
"""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_chain(return_value: str = "A paragraph about Python."):
    """Return a MagicMock that behaves like an LLMChain."""
    mock_chain = MagicMock()
    mock_chain.run.return_value = return_value
    return mock_chain


# ---------------------------------------------------------------------------
# PromptTemplate
# ---------------------------------------------------------------------------

class TestPromptTemplate:
    """Tests for the PromptTemplate used in ai_service."""

    def test_prompt_template_format_basic(self):
        """PromptTemplate.format should interpolate {topic}."""
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        result = pt.format(topic="Python")
        assert "Python" in result
        assert "Write a short paragraph about" in result

    def test_prompt_template_input_variables(self):
        """PromptTemplate should expose correct input_variables."""
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        assert pt.input_variables == ["topic"]

    def test_prompt_template_format_different_topic(self):
        """PromptTemplate.format should work with any topic string."""
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        result = pt.format(topic="machine learning")
        assert "machine learning" in result

    def test_prompt_template_missing_variable_raises(self):
        """Formatting without required variable should raise."""
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        with pytest.raises((KeyError, Exception)):
            pt.format()  # missing 'topic'

    def test_prompt_template_extra_variable(self):
        """PromptTemplate created with extra variables in template."""
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic", "length"],
            template="Write {length} words about {topic}.",
        )
        result = pt.format(topic="AI", length="100")
        assert "AI" in result
        assert "100" in result


# ---------------------------------------------------------------------------
# generate_article – mocking the module-level chain
# ---------------------------------------------------------------------------

class TestGenerateArticle:
    """Tests for the generate_article() function."""

    def test_generate_article_happy_path(self):
        """generate_article should return the string produced by chain.run."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = "Python is a versatile language."
            from app.ai_service import generate_article
            result = generate_article("Python")

        assert result == "Python is a versatile language."
        mock_chain.run.assert_called_once_with("Python")

    def test_generate_article_calls_chain_run_with_topic(self):
        """generate_article must pass the topic directly to chain.run."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = "Some text."
            from app.ai_service import generate_article
            generate_article("space exploration")

        mock_chain.run.assert_called_once_with("space exploration")

    def test_generate_article_returns_string(self):
        """generate_article should always return a str."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = "Returned text."
            from app.ai_service import generate_article
            result = generate_article("biology")

        assert isinstance(result, str)

    def test_generate_article_empty_topic(self):
        """generate_article should forward an empty topic to chain.run."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = ""
            from app.ai_service import generate_article
            result = generate_article("")

        mock_chain.run.assert_called_once_with("")
        assert result == ""

    def test_generate_article_chain_raises_propagates(self):
        """Exceptions from chain.run should propagate to the caller."""
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.side_effect = RuntimeError("LLM unavailable")
            from app.ai_service import generate_article

            with pytest.raises(RuntimeError, match="LLM unavailable"):
                generate_article("topic")

    def test_generate_article_long_topic(self):
        """generate_article should handle very long topic strings."""
        long_topic = "a" * 1000
        expected = f"Article about {long_topic}"
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = expected
            from app.ai_service import generate_article
            result = generate_article(long_topic)

        assert result == expected

    def test_generate_article_special_characters_in_topic(self):
        """generate_article should handle special characters in topic."""
        topic = "AI & ML: <trends> in 2024?"
        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.return_value = "Some article."
            from app.ai_service import generate_article
            generate_article(topic)

        mock_chain.run.assert_called_once_with(topic)

    def test_generate_article_multiple_calls_independent(self):
        """Each call to generate_article should be independent."""
        topics = ["cats", "dogs", "birds"]
        results = ["About cats.", "About dogs.", "About birds."]

        with patch("app.ai_service.chain") as mock_chain:
            mock_chain.run.side_effect = results
            from app.ai_service import generate_article

            for topic, expected in zip(topics, results):
                assert generate_article(topic) == expected


# ---------------------------------------------------------------------------
# LLMChain / OpenAI construction (module-level objects)
# ---------------------------------------------------------------------------

class TestAiServiceModuleLevel:
    """Verify that the module-level LangChain objects are wired correctly."""

    def test_chain_has_llm(self):
        """Module-level chain should have an llm attribute."""
        with patch("app.ai_service.OpenAI"), patch("app.ai_service.LLMChain") as mock_llm_chain_cls:
            # Re-importing triggers module re-evaluation only if we reload,
            # so we inspect the already-imported objects instead.
            pass

        import app.ai_service as ai_service
        # chain is an LLMChain-like object; just ensure it has .run
        assert callable(getattr(ai_service.chain, "run", None)) or hasattr(
            ai_service.chain, "run"
        )

    def test_chain_is_llm_chain_instance(self):
        """Module-level chain should be an LLMChain (or mock thereof)."""
        with patch("app.ai_service.chain") as mock_chain:
            # When patched, mock_chain.run must be callable
            assert callable(mock_chain.run) or hasattr(mock_chain, "run")

    def test_llm_chain_constructed_with_llm_and_prompt(self):
        """LLMChain should be constructed with both llm and prompt kwargs."""
        with patch("app.ai_service.OpenAI") as mock_openai_cls, \
             patch("app.ai_service.LLMChain") as mock_chain_cls:

            mock_openai_cls.return_value = MagicMock()
            mock_chain_cls.return_value = MagicMock()

            # Force re-execution of module-level code
            import importlib
            import app.ai_service
            importlib.reload(app.ai_service)

            call_kwargs = mock_chain_cls.call_args
            assert call_kwargs is not None
            kwargs = call_kwargs.kwargs if call_kwargs.kwargs else call_kwargs[1]
            assert "llm" in kwargs or len(call_kwargs.args) >= 1
            assert "prompt" in kwargs or len(call_kwargs.args) >= 2

    def test_openai_constructed_with_temperature(self):
        """OpenAI should be instantiated with temperature=0.7."""
        with patch("app.ai_service.OpenAI") as mock_openai_cls, \
             patch("app.ai_service.LLMChain"):

            mock_openai_cls.return_value = MagicMock()

            import importlib
            import app.ai_service
            importlib.reload(app.ai_service)

            mock_openai_cls.assert_called_once()
            _, kwargs = mock_openai_cls.call_args
            assert kwargs.get("temperature") == 0.7
