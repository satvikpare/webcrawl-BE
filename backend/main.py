from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from scraper import scrape_website
from chunker import chunk_text
from vector_store import store_embeddings, get_retriever
from qa_engine import load_qa_chain_and_model
from fastapi.middleware.cors import CORSMiddleware
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Website Q&A API", description="Query websites and get AI-powered answers")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", 
        "http://localhost:8080",  # Add port 8080 where frontend is actually running
        "http://localhost:3000", 
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8080"   # Add 127.0.0.1 version too
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],  # Explicitly add OPTIONS
    allow_headers=["*"],
)

# Global variables to store retriever and QA chain
retriever = None
qa_chain = None
current_url = None

class QueryRequest(BaseModel):
    url: str
    question: str

class QueryResponse(BaseModel):
    answer: str
    source_url: str

@app.get("/")
def read_root():
    return {"message": "AI Website Q&A API is running!", "status": "healthy"}

@app.get("/health")
def health_check():
    return {"status": "healthy", "message": "API is running"}

@app.post("/query", response_model=QueryResponse)
def handle_query(data: QueryRequest):
    global retriever, qa_chain, current_url

    try:
        logger.info(f"Processing query for URL: {data.url}")
        logger.info(f"Question: {data.question}")

        # Check if we need to scrape a new website
        if current_url != data.url or retriever is None:
            logger.info(f"Scraping new website: {data.url}")
            text = scrape_website(data.url)
            
            if not text or len(text.strip()) < 10:
                raise HTTPException(status_code=400, detail="Could not extract meaningful content from the website")
            
            chunks = chunk_text(text)
            vectordb = store_embeddings(chunks)
            retriever = get_retriever(vectordb)
            current_url = data.url
            logger.info("Website content processed and stored")

        # Load QA chain if not already loaded
        if qa_chain is None:
            logger.info("Loading QA chain")
            qa_chain, llm = load_qa_chain_and_model()

        # Get relevant documents and generate answer
        docs = retriever.get_relevant_documents(data.question)
        if not docs:
            raise HTTPException(status_code=404, detail="No relevant information found for your question")
        
        answer = qa_chain.run(input_documents=docs, question=data.question)
        
        logger.info("Query processed successfully")
        return QueryResponse(answer=answer, source_url=data.url)

    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing your request: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

