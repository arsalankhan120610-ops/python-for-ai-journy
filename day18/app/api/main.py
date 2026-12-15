# day17/app/api/main.py
import logging
from fastapi import FastAPI
from pydantic import BaseModel
from app.services.rag_engine import RAGEngine

# 1. Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 2. Create the FastAPI app
app = FastAPI(title="Professional RAG API")

# 3. Initialize the RAG Engine (loads PDF, sets up DB)
logger.info("Initializing RAG Engine...")
rag_engine = RAGEngine()
logger.info("RAG Engine initialized successfully!")

# 4. Define the request model
class ChatRequest(BaseModel):
    question: str

# 5. Create the endpoint
@app.post("/chat")
def chat(request: ChatRequest):
    logger.info(f"Received question: {request.question}")
    try:
        answer = rag_engine.answer(request.question)
        logger.info("Answer generated successfully!")
        return {
            "question": request.question,
            "answer": answer
        }
    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        return {"error": str(e)}