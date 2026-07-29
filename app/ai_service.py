from langchain_openai import OpenAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


prompt = PromptTemplate(
    input_variables=["topic"],
    template="Write a short paragraph about {topic}.",
)

llm = OpenAI(temperature=0.7)

chain = prompt | llm | StrOutputParser()


def generate_article(topic: str) -> str:
    return chain.invoke({"topic": topic})
