import os
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

CHROMA_DIR = "chroma_store"
os.makedirs(CHROMA_DIR, exist_ok=True)

def store_embeddings(chunks):
    embeddings = OllamaEmbeddings(model="llama3.2:1b")
    vectordb = Chroma.from_texts(chunks, embedding=embeddings, persist_directory=CHROMA_DIR)
    vectordb.persist()
    return vectordb

def get_retriever(vectordb):
    return vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 5})

