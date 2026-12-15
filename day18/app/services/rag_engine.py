# day18/app/services/rag_engine.py
import ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from app.core import config
from app.services.database import VectorDatabase
from app.services.reranker import Reranker  # NEW

class RAGEngine:
    def __init__(self):
        self.db = VectorDatabase()
        self.reranker = Reranker()  # NEW
        self.chunks = []
        self.chunk_texts = []
        self.bm25 = None
        self.load_data()

    def load_data(self):
        # 1. Load PDF
        loader = PyPDFLoader(config.PDF_PATH)
        document = loader.load()

        # 2. Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )
        self.chunks = splitter.split_documents(document)
        self.chunk_texts = [chunk.page_content for chunk in self.chunks]

        # 3. Store in Vector Database (ChromaDB)
        self.db.add_documents(self.chunks, self.chunk_texts)

        # 4. Setup BM25 (Keyword Search)
        tokenized_chunks = [text.lower().split() for text in self.chunk_texts]
        self.bm25 = BM25Okapi(tokenized_chunks)
        print("RAG Engine is ready!")

    def hybrid_search(self, query, n_results=10):
        # 1. Vector Search from ChromaDB
        vector_docs = self.db.search(query, n_results=n_results)

        # 2. Keyword Search from BM25
        tokenized_query = query.lower().split()
        bm25_docs = self.bm25.get_top_n(tokenized_query, self.chunk_texts, n=n_results)

        # 3. Combine and remove duplicates
        combined = list(set(vector_docs + bm25_docs))
        return combined

    def answer(self, query: str) -> str:
        # 1. Get a lot of candidate chunks from Hybrid Search
        candidate_chunks = self.hybrid_search(query, n_results=10)

        # 2. Rerank and get the top 2 best chunks
        best_chunks = self.reranker.rerank(query, candidate_chunks, top_k=2)

        # 3. Join them into context
        context = "\n".join(best_chunks)

        # 4. Build the prompt
        prompt = f"""You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question: {query}
"""
        # 5. Call Ollama
        response = ollama.chat(model=config.LLM_MODEL, messages=[
            {'role': 'user', 'content': prompt}
        ])
        return response['message']['content']