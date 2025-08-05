from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=256)
    docs = splitter.create_documents([text])
    return [doc.page_content for doc in docs]

