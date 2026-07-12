"""
Tests for app/ai_service.py

Covers:
- generate_article() happy path
- generate_article() with various topics
- Error propagation from the chain
- LLMChain / PromptTemplate construction (post-langchain major-version bump)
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
    """
    Build a minimal fake `langchain` package tree so that importing
    app.ai_service never tries to contact OpenAI or import the real
    (potentially absent) langchain package.
    """
    # Top-level langchain namespace
    langchain_mod = types.ModuleType("langchain")

    # langchain.prompts
    prompts_mod = types.ModuleType("langchain.prompts")

    class FakePromptTemplate:
        def __init__(self, input_variables, template):
            self.input_variables = input_variables
            self.template = template

    prompts_mod.PromptTemplate = FakePromptTemplate
    langchain_mod.prompts = prompts_mod

    # Fake OpenAI LLM
    class FakeOpenAI:
        def __init__(self, temperature=0.7):
            self.temperature = temperature

    # Fake LLMChain
    class FakeLLMChain:
        def __init__(self, llm, prompt):
            self.llm = llm
            self.prompt = prompt

        def run(self, topic):
            return f"Generated content about: {topic}"

    langchain_mod.OpenAI = FakeOpenAI
    langchain_mod.LLMChain = FakeLLMChain

    return langchain_mod, prompts_mod


@pytest.fixture(autouse=True)
def patch_langchain_modules():
    """
    Patch sys.modules so that every test in this file uses the fake
    langchain implementation, preventing any real API calls.
    """
    langchain_mod, prompts_mod = _make_fake_langchain()

    with patch.dict(
        sys.modules,
        {
            "langchain": langchain_mod,
            "langchain.prompts": prompts_mod,
        },
    ):
        # Re-import app.ai_service with the patched modules in place
        if "app.ai_service" in sys.modules:
            del sys.modules["app.ai_service"]
        yield


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGenerateArticle:
    """Tests for the generate_article() function."""

    def _get_module(self):
        """Import (or re-import) ai_service after patching."""
        if "app.ai_service" in sys.modules:
            del sys.modules["app.ai_service"]
        import app.ai_service as ai_service
        return ai_service

    def test_returns_string(self):
        ai_service = self._get_module()
        result = ai_service.generate_article("Python")
        assert isinstance(result, str)

    def test_happy_path_content(self):
        ai_service = self._get_module()
        result = ai_service.generate_article("machine learning")
        assert "machine learning" in result

    def test_different_topics_produce_output(self):
        ai_service = self._get_module()
        topics = ["space", "history", "cooking", "technology"]
        for topic in topics:
            result = ai_service.generate_article(topic)
            assert isinstance(result, str)
            assert len(result) > 0

    def test_empty_topic_string(self):
        ai_service = self._get_module()
        # Should not raise; returns a string (even if semantically odd)
        result = ai_service.generate_article("")
        assert isinstance(result, str)

    def test_chain_run_called_with_topic(self):
        ai_service = self._get_module()
        with patch.object(ai_service.chain, "run", return_value="mocked output") as mock_run:
            result = ai_service.generate_article("AI ethics")
            mock_run.assert_called_once_with("AI ethics")
            assert result == "mocked output"

    def test_chain_run_exception_propagates(self):
        ai_service = self._get_module()
        with patch.object(ai_service.chain, "run", side_effect=RuntimeError("LLM error")):
            with pytest.raises(RuntimeError, match="LLM error"):
                ai_service.generate_article("any topic")

    def test_chain_run_value_error_propagates(self):
        ai_service = self._get_module()
        with patch.object(ai_service.chain, "run", side_effect=ValueError("bad input")):
            with pytest.raises(ValueError, match="bad input"):
                ai_service.generate_article("bad topic")

    def test_prompt_template_input_variables(self):
        ai_service = self._get_module()
        assert "topic" in ai_service.prompt.input_variables

    def test_prompt_template_contains_placeholder(self):
        ai_service = self._get_module()
        assert "{topic}" in ai_service.prompt.template

    def test_llm_chain_uses_correct_llm(self):
        ai_service = self._get_module()
        # The chain should be wired to the module-level llm
        assert ai_service.chain.llm is ai_service.llm

    def test_llm_chain_uses_correct_prompt(self):
        ai_service = self._get_module()
        assert ai_service.chain.prompt is ai_service.prompt

    def test_llm_temperature_set(self):
        ai_service = self._get_module()
        assert ai_service.llm.temperature == 0.7

    def test_generate_article_unicode_topic(self):
        ai_service = self._get_module()
        result = ai_service.generate_article("café culture 日本語")
        assert isinstance(result, str)

    def test_generate_article_long_topic(self):
        ai_service = self._get_module()
        long_topic = "a" * 500
        result = ai_service.generate_article(long_topic)
        assert isinstance(result, str)

    def test_generate_article_special_chars_topic(self):
        ai_service = self._get_module()
        result = ai_service.generate_article("topic with <special> & 'chars'")
        assert isinstance(result, str)

    def test_chain_run_returns_empty_string(self):
        ai_service = self._get_module()
        with patch.object(ai_service.chain, "run", return_value=""):
            result = ai_service.generate_article("silent topic")
            assert result == ""

    def test_generate_article_multiple_calls(self):
        """Consecutive calls should each delegate to chain.run."""
        ai_service = self._get_module()
        responses = ["first", "second", "third"]
        with patch.object(ai_service.chain, "run", side_effect=responses) as mock_run:
            for i, topic in enumerate(["t1", "t2", "t3"]):
                assert ai_service.generate_article(topic) == responses[i]
            assert mock_run.call_count == 3
