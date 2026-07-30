"""
Tests for app/ai_service.py

Exercises the LangChain API usage (PromptTemplate, LLMChain, OpenAI) as used
in the project, mocking out all real LLM calls.  The suite covers both the
happy-path and a variety of error / edge cases.

NOTE: Because app/ai_service.py instantiates the LangChain objects at *import*
time (module-level code), we patch the symbols before the module is first
imported and, where the module is already cached, reload it after patching.
"""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch, PropertyMock

import pytest


# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

def _make_fake_langchain():
    """Return a lightweight fake `langchain` package tree."""
    langchain_mod = types.ModuleType("langchain")
    prompts_mod = types.ModuleType("langchain.prompts")

    # PromptTemplate – minimal stub
    class FakePromptTemplate:
        def __init__(self, input_variables, template):
            self.input_variables = input_variables
            self.template = template

    # OpenAI stub
    class FakeOpenAI:
        def __init__(self, temperature=0.7):
            self.temperature = temperature

    # LLMChain stub
    class FakeLLMChain:
        def __init__(self, llm, prompt):
            self.llm = llm
            self.prompt = prompt

        def run(self, topic):
            return f"Generated article about: {topic}"

    langchain_mod.OpenAI = FakeOpenAI
    langchain_mod.LLMChain = FakeLLMChain
    prompts_mod.PromptTemplate = FakePromptTemplate

    langchain_mod.prompts = prompts_mod
    return langchain_mod, prompts_mod


# ---------------------------------------------------------------------------
# Fixture: ensure app.ai_service is freshly loaded with our stubs
# ---------------------------------------------------------------------------

@pytest.fixture()
def ai_service(monkeypatch):
    """Yield the ai_service module with all LangChain symbols stubbed out."""
    fake_lc, fake_prompts = _make_fake_langchain()

    # Patch sys.modules so that both `import langchain` and
    # `from langchain.prompts import ...` resolve to our stubs.
    monkeypatch.setitem(sys.modules, "langchain", fake_lc)
    monkeypatch.setitem(sys.modules, "langchain.prompts", fake_prompts)

    # Remove any previously imported version of our module so we get a
    # fresh load that picks up the patched symbols.
    monkeypatch.delitem(sys.modules, "app.ai_service", raising=False)

    import app.ai_service as module  # noqa: PLC0415
    return module


# ---------------------------------------------------------------------------
# Tests: module-level object construction
# ---------------------------------------------------------------------------

class TestModuleLevelObjects:
    def test_prompt_template_input_variables(self, ai_service):
        assert ai_service.prompt.input_variables == ["topic"]

    def test_prompt_template_contains_placeholder(self, ai_service):
        assert "{topic}" in ai_service.prompt.template

    def test_llm_created_with_temperature(self, ai_service):
        assert ai_service.llm.temperature == 0.7

    def test_chain_links_llm_and_prompt(self, ai_service):
        assert ai_service.chain.llm is ai_service.llm
        assert ai_service.chain.prompt is ai_service.prompt


# ---------------------------------------------------------------------------
# Tests: generate_article happy-path
# ---------------------------------------------------------------------------

class TestGenerateArticle:
    def test_returns_string(self, ai_service):
        result = ai_service.generate_article("Python")
        assert isinstance(result, str)

    def test_result_contains_topic(self, ai_service):
        result = ai_service.generate_article("Machine Learning")
        assert "Machine Learning" in result

    def test_delegates_to_chain_run(self, ai_service):
        """generate_article must delegate to chain.run()."""
        ai_service.chain.run = MagicMock(return_value="mocked output")
        result = ai_service.generate_article("testing")
        ai_service.chain.run.assert_called_once_with("testing")
        assert result == "mocked output"

    def test_passes_topic_unchanged(self, ai_service):
        ai_service.chain.run = MagicMock(return_value="ok")
        ai_service.generate_article("  spaces around  ")
        ai_service.chain.run.assert_called_once_with("  spaces around  ")

    def test_empty_topic(self, ai_service):
        ai_service.chain.run = MagicMock(return_value="empty response")
        result = ai_service.generate_article("")
        ai_service.chain.run.assert_called_once_with("")
        assert result == "empty response"

    def test_unicode_topic(self, ai_service):
        ai_service.chain.run = MagicMock(return_value="unicode ok")
        result = ai_service.generate_article("日本語のトピック")
        ai_service.chain.run.assert_called_once_with("日本語のトピック")
        assert result == "unicode ok"

    def test_long_topic(self, ai_service):
        long_topic = "x" * 10_000
        ai_service.chain.run = MagicMock(return_value="long ok")
        result = ai_service.generate_article(long_topic)
        ai_service.chain.run.assert_called_once_with(long_topic)
        assert result == "long ok"


# ---------------------------------------------------------------------------
# Tests: error / edge cases
# ---------------------------------------------------------------------------

class TestGenerateArticleErrors:
    def test_chain_run_raises_propagates(self, ai_service):
        ai_service.chain.run = MagicMock(side_effect=RuntimeError("LLM timeout"))
        with pytest.raises(RuntimeError, match="LLM timeout"):
            ai_service.generate_article("topic")

    def test_chain_run_raises_value_error(self, ai_service):
        ai_service.chain.run = MagicMock(side_effect=ValueError("bad input"))
        with pytest.raises(ValueError, match="bad input"):
            ai_service.generate_article("topic")

    def test_chain_run_returns_none_propagates(self, ai_service):
        """If chain.run() returns None the function should still return it."""
        ai_service.chain.run = MagicMock(return_value=None)
        result = ai_service.generate_article("topic")
        assert result is None


# ---------------------------------------------------------------------------
# Tests: PromptTemplate construction details (LangChain API surface)
# ---------------------------------------------------------------------------

class TestPromptTemplateAPI:
    def test_template_string_format(self, ai_service):
        """The template must be formattable with a 'topic' kwarg."""
        rendered = ai_service.prompt.template.format(topic="AI safety")
        assert "AI safety" in rendered

    def test_input_variables_is_list(self, ai_service):
        assert isinstance(ai_service.prompt.input_variables, list)

    def test_input_variables_length(self, ai_service):
        assert len(ai_service.prompt.input_variables) == 1


# ---------------------------------------------------------------------------
# Tests: LLMChain.run is called (not invoke / predict) – API compatibility
# ---------------------------------------------------------------------------

class TestLLMChainRunAPIUsage:
    """
    Verify that generate_article uses chain.run() – the LangChain 0.x API that
    was the target at the time of writing – and not the newer invoke() API,
    ensuring predictable behaviour across the declared version range.
    """

    def test_run_method_called_not_invoke(self, ai_service):
        ai_service.chain.run = MagicMock(return_value="via run")
        ai_service.chain.invoke = MagicMock(return_value={"text": "via invoke"})
        ai_service.generate_article("cats")
        ai_service.chain.run.assert_called_once()
        ai_service.chain.invoke.assert_not_called()

    def test_run_called_exactly_once_per_generate(self, ai_service):
        ai_service.chain.run = MagicMock(return_value="x")
        for i in range(5):
            ai_service.generate_article(f"topic {i}")
        assert ai_service.chain.run.call_count == 5
