from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain


prompt = PromptTemplate(
    input_variables=["topic"],
    template="Write a short paragraph about {topic}.",
)

def _make_llm():
    try:
        from langchain_openai import OpenAI as _OpenAI
    except ImportError:
        try:
            from langchain_community.llms import OpenAI as _OpenAI
        except ImportError:
            from langchain.llms import OpenAI as _OpenAI
    return _OpenAI(temperature=0.7)


class _LazyLLM:
    """Defers LLM construction until first attribute access."""
    _instance = None

    def _get(self):
        if self._instance is None:
            self._instance = _make_llm()
        return self._instance

    def __getattr__(self, item):
        return getattr(self._get(), item)


llm = _LazyLLM()

chain = LLMChain(llm=llm, prompt=prompt)


def generate_article(topic: str) -> str:
    return chain.run(topic)
