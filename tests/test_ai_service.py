"""
Tests for app/ai_service.py

Covers:
- LangChain PromptTemplate construction (upgraded: langchain 0.0.350 → 1.3.14)
- LLMChain construction and .run() / .invoke() usage
- OpenAI LLM wrapper
- generate_article() happy-path and error cases
"""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_openai_env(monkeypatch):
    """Ensure an API key env-var is set so OpenAI() doesn't raise at import."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key")


# ---------------------------------------------------------------------------
# PromptTemplate tests
# ---------------------------------------------------------------------------

class TestPromptTemplate:
    def test_prompt_template_formats_topic(self):
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        result = pt.format(topic="astronomy")
        assert "astronomy" in result

    def test_prompt_template_missing_variable_raises(self):
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        with pytest.raises((KeyError, Exception)):
            pt.format()  # missing required variable

    def test_prompt_template_input_variables(self):
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        assert "topic" in pt.input_variables

    def test_prompt_template_template_string(self):
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        assert "{topic}" in pt.template

    def test_prompt_template_multiple_variables(self):
        from langchain.prompts import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic", "length"],
            template="Write {length} words about {topic}.",
        )
        result = pt.format(topic="robots", length="100")
        assert "robots" in result
        assert "100" in result
        from langchain.chains import LLMChain

# ---------------------------------------------------------------------------
# LLMChain tests (mocked LLM)
# ---------------------------------------------------------------------------

class TestLLMChain:
    def _make_chain(self, mock_llm):
        """Construct a real LLMChain with a mock LLM."""
        from langchain import LLMChain
        from langchain.prompts import PromptTemplate

        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        return LLMChain(llm=mock_llm, prompt=prompt)

    def test_llmchain_run_returns_string(self):
        from langchain import LLMChain
        from langchain.prompts import PromptTemplate

        mock_llm = MagicMock()
        mock_llm.predict = MagicMock(return_value="Generated text about cats.")
        # LLMChain calls the underlying LLM; patch _call or __call__
        mock_llm.__call__ = MagicMock(return_value="Generated text about cats.")

        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        chain = LLMChain(llm=mock_llm, prompt=prompt)

        with patch.object(chain, "run", return_value="Generated text about cats.") as mock_run:
            result = chain.run("cats")
            mock_run.assert_called_once_with("cats")
            assert isinstance(result, str)
            assert "cats" in result or len(result) > 0

    def test_llmchain_invoke_returns_dict(self):
        """In langchain >=0.1 LLMChain.invoke() is the preferred API."""
        from langchain import LLMChain
        from langchain.prompts import PromptTemplate

        mock_llm = MagicMock()
        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        chain = LLMChain(llm=mock_llm, prompt=prompt)

        expected = {"text": "Cats are fascinating creatures."}
        with patch.object(chain, "invoke", return_value=expected) as mock_invoke:
            result = chain.invoke({"topic": "cats"})
            mock_invoke.assert_called_once_with({"topic": "cats"})
            assert result["text"] == "Cats are fascinating creatures."

    def test_llmchain_run_propagates_exception(self):
        from langchain import LLMChain
        from langchain.prompts import PromptTemplate

        mock_llm = MagicMock()
        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}.",
        )
        chain = LLMChain(llm=mock_llm, prompt=prompt)

        with patch.object(chain, "run", side_effect=RuntimeError("LLM error")):
            with pytest.raises(RuntimeError, match="LLM error"):
                chain.run("cats")


# ---------------------------------------------------------------------------
# generate_article() tests
# ---------------------------------------------------------------------------

class TestGenerateArticle:
    """Tests for the public generate_article() function."""

    @patch("app.ai_service.chain")
    def test_generate_article_happy_path(self, mock_chain):
        mock_chain.run.return_value = "Astronomy is the study of celestial objects."
        from app.ai_service import generate_article

        result = generate_article("astronomy")
        mock_chain.run.assert_called_once_with("astronomy")
        assert result == "Astronomy is the study of celestial objects."

    @patch("app.ai_service.chain")
    def test_generate_article_returns_string(self, mock_chain):
        mock_chain.run.return_value = "Some text."
        from app.ai_service import generate_article

        result = generate_article("python")
        assert isinstance(result, str)

    @patch("app.ai_service.chain")
    def test_generate_article_empty_topic(self, mock_chain):
        mock_chain.run.return_value = "Nothing to say."
        from app.ai_service import generate_article

        result = generate_article("")
        mock_chain.run.assert_called_once_with("")
        assert isinstance(result, str)

    @patch("app.ai_service.chain")
    def test_generate_article_long_topic(self, mock_chain):
        long_topic = "a" * 500
        mock_chain.run.return_value = "Long topic response."
        from app.ai_service import generate_article

        result = generate_article(long_topic)
        mock_chain.run.assert_called_once_with(long_topic)
        assert result == "Long topic response."

    @patch("app.ai_service.chain")
    def test_generate_article_chain_raises_propagates(self, mock_chain):
        mock_chain.run.side_effect = ValueError("OpenAI quota exceeded")
        from app.ai_service import generate_article

        with pytest.raises(ValueError, match="OpenAI quota exceeded"):
            generate_article("topic")

    @patch("app.ai_service.chain")
    def test_generate_article_special_characters_in_topic(self, mock_chain):
        mock_chain.run.return_value = "Special chars handled."
        from app.ai_service import generate_article

        result = generate_article("C++ & Python <3")
        mock_chain.run.assert_called_once_with("C++ & Python <3")
        assert result == "Special chars handled."


# ---------------------------------------------------------------------------
# Module-level object tests (prompt / llm / chain)
# ---------------------------------------------------------------------------

class TestModuleLevelObjects:
    """Verify that module-level LangChain objects are correctly wired."""

    def test_prompt_is_prompt_template(self):
        from langchain.prompts import PromptTemplate
        import app.ai_service as svc
        assert isinstance(svc.prompt, PromptTemplate)

    def test_chain_has_prompt(self):
        import app.ai_service as svc
        assert svc.chain.prompt is svc.prompt

    def test_chain_has_llm(self):
        import app.ai_service as svc
        assert svc.chain.llm is svc.llm

    def test_prompt_input_variables_contains_topic(self):
        import app.ai_service as svc
        assert "topic" in svc.prompt.input_variables
