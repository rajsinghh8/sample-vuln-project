"""
Tests for app/ai_service.py

Covers:
- generate_article() happy path
- generate_article() with empty/edge-case topics
- LLMChain.run() error propagation
- Module-level object construction (PromptTemplate, OpenAI, LLMChain)

The upgraded langchain (0.0.350 → 1.3.13) moved several symbols; we patch at
the locations where the *application* imports them so the tests remain valid
regardless of the internal langchain restructure.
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
    app.ai_service does not require a real langchain installation or API key.
    """
    fake_lc = types.ModuleType("langchain")

    # --- PromptTemplate stub ---
    class FakePromptTemplate:
        def __init__(self, input_variables, template):
            self.input_variables = input_variables
            self.template = template

    fake_prompts = types.ModuleType("langchain.prompts")
    fake_prompts.PromptTemplate = FakePromptTemplate

    # --- OpenAI stub ---
    class FakeOpenAI:
        def __init__(self, temperature=0.7, **kwargs):
            self.temperature = temperature

    # --- LLMChain stub ---
    class FakeLLMChain:
        def __init__(self, llm, prompt):
            self.llm = llm
            self.prompt = prompt

        def run(self, topic):
            return f"Generated text about {topic}"

    fake_lc.OpenAI = FakeOpenAI
    fake_lc.LLMChain = FakeLLMChain
    fake_lc.prompts = fake_prompts

    return fake_lc, fake_prompts


@pytest.fixture(autouse=True)
def _patch_langchain_modules(monkeypatch):
    """
    Inject fake langchain modules before every test so we never need a real
    OpenAI key or a live network.
    """
    fake_lc, fake_prompts = _make_fake_langchain()

    monkeypatch.setitem(sys.modules, "langchain", fake_lc)
    monkeypatch.setitem(sys.modules, "langchain.prompts", fake_prompts)

    # Remove cached app.ai_service so it re-imports with our stubs
    monkeypatch.delitem(sys.modules, "app.ai_service", raising=False)

    yield


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGenerateArticle:
    def _import(self):
        import app.ai_service as svc
        return svc

    def test_happy_path_returns_string(self):
        svc = self._import()
        result = svc.generate_article("climate change")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_happy_path_content_contains_topic(self):
        svc = self._import()
        result = svc.generate_article("quantum computing")
        assert "quantum computing" in result

    def test_different_topics_produce_different_results(self):
        svc = self._import()
        r1 = svc.generate_article("cats")
        r2 = svc.generate_article("dogs")
        assert r1 != r2

    def test_empty_string_topic(self):
        svc = self._import()
        # Should not raise; result is a string (possibly empty)
        result = svc.generate_article("")
        assert isinstance(result, str)

    def test_whitespace_only_topic(self):
        svc = self._import()
        result = svc.generate_article("   ")
        assert isinstance(result, str)

    def test_very_long_topic(self):
        svc = self._import()
        long_topic = "a" * 1000
        result = svc.generate_article(long_topic)
        assert isinstance(result, str)

    def test_special_characters_in_topic(self):
        svc = self._import()
        result = svc.generate_article("🚀 rockets & <science>")
        assert isinstance(result, str)

    def test_chain_run_called_with_topic(self, monkeypatch):
        """Verify that generate_article delegates to chain.run with the topic."""
        svc = self._import()
        mock_run = MagicMock(return_value="mocked response")
        monkeypatch.setattr(svc.chain, "run", mock_run)

        result = svc.generate_article("AI")
        mock_run.assert_called_once_with("AI")
        assert result == "mocked response"

    def test_chain_run_exception_propagates(self, monkeypatch):
        svc = self._import()
        monkeypatch.setattr(svc.chain, "run", MagicMock(side_effect=RuntimeError("LLM error")))

        with pytest.raises(RuntimeError, match="LLM error"):
            svc.generate_article("anything")

    def test_chain_run_value_error_propagates(self, monkeypatch):
        svc = self._import()
        monkeypatch.setattr(svc.chain, "run", MagicMock(side_effect=ValueError("bad input")))

        with pytest.raises(ValueError, match="bad input"):
            svc.generate_article("topic")


class TestModuleLevelObjects:
    """Verify that module-level objects are constructed correctly on import."""

    def test_prompt_template_input_variables(self):
        import app.ai_service as svc
        assert svc.prompt.input_variables == ["topic"]

    def test_prompt_template_contains_placeholder(self):
        import app.ai_service as svc
        assert "{topic}" in svc.prompt.template

    def test_llm_temperature(self):
        import app.ai_service as svc
        assert svc.llm.temperature == 0.7

    def test_chain_has_llm(self):
        import app.ai_service as svc
        assert svc.chain.llm is svc.llm

    def test_chain_has_prompt(self):
        import app.ai_service as svc
        assert svc.chain.prompt is svc.prompt
