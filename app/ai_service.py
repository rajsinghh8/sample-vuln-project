from langchain.llms import OpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate


prompt = PromptTemplate(
    input_variables=["topic"],
    template="Write a short paragraph about {topic}.",
)

llm = OpenAI(temperature=0.7)

chain = LLMChain(llm=llm, prompt=prompt)


def generate_article(topic: str) -> str:
    return chain.run({"topic": topic})
