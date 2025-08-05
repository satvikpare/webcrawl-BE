from langchain_ollama import OllamaLLM
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

def load_qa_chain_and_model():
    llm = OllamaLLM(model="llama3.2:1b")
    prompt_template = """You are a chatbot. Use the context below to answer the question.
If you don't know, say you don't know. Don't make things up.

Context:
{context}

Question:
{question}

Answer:"""

    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(llm, chain_type="stuff", prompt=prompt)
    return chain, llm

