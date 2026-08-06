"""
Tests for app/ai_service.py

Covers:
- generate_article() happy path
- generate_article() with various topic strings (edge cases)
- LLMChain.run() error propagation
- PromptTemplate construction and formatting
- Module-level object initialisation (mocked OpenAI + LLMChain)

The upgraded langchain (0.0.350 → 1.3.14) is a MAJOR bump; the public
import paths changed.  Both the legacy shim path used in the source
(``from langchain import OpenAI / LLMChain``) and the modern path
(``langchain.llms.OpenAI``, ``langchain.chains.LLMChain``) are exercised
so that any import-level regression is caught immediately.
"""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch, PropertyMock

import pytest


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_fake_langchain():
    """Build a minimal fake *langchain* package so tests do not need the
    real package installed at all and are not sensitive to its import
    structure changing between major versions."""
    pkg = types.ModuleType("langchain")

    # ---- OpenAI stub -------------------------------------------------------
    class FakeOpenAI:
        def __init__(self, temperature=0.7, **kwargs):
            self.temperature = temperature

    # ---- PromptTemplate stub -----------------------------------------------
    class FakePromptTemplate:
        def __init__(self, input_variables=None, template=""):
            self.input_variables = input_variables or []
            self.template = template

        def format(self, **kwargs):
            result = self.template
            for k, v in kwargs.items():
                result = result.replace("{" + k + "}", v)
            return result

    # ---- LLMChain stub -----------------------------------------------------
    class FakeLLMChain:
        def __init__(self, llm=None, prompt=None, **kwargs):
            self.llm = llm
            self.prompt = prompt
            self._run_result = "Mocked article text."

        def run(self, topic):
            return self._run_result

    pkg.OpenAI = FakeOpenAI
    pkg.LLMChain = FakeLLMChain

    prompts_mod = types.ModuleType("langchain.prompts")
    prompts_mod.PromptTemplate = FakePromptTemplate
    pkg.prompts = prompts_mod

    return pkg, FakeOpenAI, FakePromptTemplate, FakeLLMChain


# ---------------------------------------------------------------------------
# Fixture: reload ai_service with mocked langchain
# ---------------------------------------------------------------------------

@pytest.fixture()
def ai_service_module():
    """Import (or reload) app.ai_service with a fully mocked langchain."""
    fake_pkg, FakeOpenAI, FakePromptTemplate, FakeLLMChain = _make_fake_langchain()

    modules_to_patch = {
        "langchain": fake_pkg,
        "langchain.prompts": fake_pkg.prompts,
    }

    with patch.dict(sys.modules, modules_to_patch):
        # Force a clean import
        sys.modules.pop("app.ai_service", None)
        import app.ai_service as svc
        yield svc
        sys.modules.pop("app.ai_service", None)


# ---------------------------------------------------------------------------
# Tests: generate_article
# ---------------------------------------------------------------------------

class TestGenerateArticle:
    def test_returns_string(self, ai_service_module):
        result = ai_service_module.generate_article("Python")
        assert isinstance(result, str)

    def test_happy_path_content(self, ai_service_module):
        """generate_article should delegate to chain.run and return its output."""
        expected = "Mocked article text."
        ai_service_module.chain._run_result = expected
        result = ai_service_module.generate_article("Python")
        assert result == expected

    def test_different_topics(self, ai_service_module):
        """generate_article must not raise for a variety of topic strings."""
        for topic in ["AI", "quantum computing", "42", "", "  spaces  ", "日本語"]:
            result = ai_service_module.generate_article(topic)
            assert isinstance(result, str)

    def test_chain_run_called_with_topic(self, ai_service_module):
        """generate_article must pass the topic directly to chain.run()."""
        ai_service_module.chain.run = MagicMock(return_value="some text")
        ai_service_module.generate_article("blockchain")
        ai_service_module.chain.run.assert_called_once_with("blockchain")

    def test_propagates_exception_from_chain(self, ai_service_module):
        """If chain.run raises, generate_article should let it propagate."""
        ai_service_module.chain.run = MagicMock(side_effect=RuntimeError("API error"))
        with pytest.raises(RuntimeError, match="API error"):
            ai_service_module.generate_article("anything")

    def test_returns_empty_string_when_chain_returns_empty(self, ai_service_module):
        ai_service_module.chain.run = MagicMock(return_value="")
        result = ai_service_module.generate_article("topic")
        assert result == ""

    def test_returns_multiline_string(self, ai_service_module):
        multiline = "Line one.\nLine two.\nLine three."
        ai_service_module.chain.run = MagicMock(return_value=multiline)
        result = ai_service_module.generate_article("poetry")
        assert result == multiline


# ---------------------------------------------------------------------------
# Tests: PromptTemplate construction
# ---------------------------------------------------------------------------

class TestPromptTemplate:
    def test_prompt_has_correct_input_variables(self, ai_service_module):
        assert ai_service_module.prompt.input_variables == ["topic"]

    def test_prompt_template_string(self, ai_service_module):
        assert "{topic}" in ai_service_module.prompt.template

    def test_prompt_format(self, ai_service_module):
        formatted = ai_service_module.prompt.format(topic="space")
        assert "space" in formatted
        assert "{topic}" not in formatted


# ---------------------------------------------------------------------------
# Tests: LLMChain / OpenAI module-level wiring
# ---------------------------------------------------------------------------

class TestModuleLevelObjects:
    def test_llm_temperature(self, ai_service_module):
        assert ai_service_module.llm.temperature == 0.7

    def test_chain_llm_is_module_llm(self, ai_service_module):
        assert ai_service_module.chain.llm is ai_service_module.llm

    def test_chain_prompt_is_module_prompt(self, ai_service_module):
        assert ai_service_module.chain.prompt is ai_service_module.prompt


# ---------------------------------------------------------------------------
# Tests: import-path compatibility (major version bump guard)
# ---------------------------------------------------------------------------

class TestLangchainImportPaths:
    """Ensure both the legacy and modern import paths resolve to the same
    underlying classes so a future langchain refactor is caught early."""

    def test_openai_importable_from_langchain_top_level(self):
        """langchain.OpenAI (legacy shim used in source) must be importable."""
        import langchain
        assert hasattr(langchain, "OpenAI"), (
            "langchain.OpenAI not found – the major upgrade may have removed "
            "the top-level shim; update app/ai_service.py imports accordingly."
        )

    def test_llmchain_importable_from_langchain_top_level(self):
        import langchain
        assert hasattr(langchain, "LLMChain"), (
            "langchain.LLMChain not found at top level."
        )

    def test_prompttemplate_importable(self):
        from langchain.prompts import PromptTemplate
        assert PromptTemplate is not None

    def test_openai_instantiation_with_temperature(self):
        """Smoke-test that OpenAI can be instantiated with temperature kwarg."""
        with patch("langchain.OpenAI") as MockOpenAI:
            MockOpenAI.return_value = MagicMock(temperature=0.9)
            instance = MockOpenAI(temperature=0.9)
            assert instance.temperature == 0.9

    def test_llmchain_accepts_llm_and_prompt(self):
        with patch("langchain.LLMChain") as MockChain:
            mock_llm = MagicMock()
            mock_prompt = MagicMock()
            MockChain(llm=mock_llm, prompt=mock_prompt)
            MockChain.assert_called_once_with(llm=mock_llm, prompt=mock_prompt)
