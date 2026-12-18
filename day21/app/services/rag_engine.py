# day19/app/services/rag_engine.py
import ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from app.core import config
from app.services.database import VectorDatabase
from app.services.reranker import Reranker

class RAGEngine:
    def __init__(self):
        self.db = VectorDatabase()
        self.reranker = Reranker()
        self.chunks = []
        self.chunk_texts = []
        self.metadatas = []
        self.bm25 = None
        self.load_data()

    def load_data(self):
       from langchain_experimental.text_splitter import SemanticChunker
       from langchain_community.embeddings import HuggingFaceEmbeddings

       loader = PyPDFLoader(config.PDF_PATH)

       document = loader.load()

       embeddings = HuggingFaceEmbeddings(model_name = config.EMBEDDING_MODEL)


       sementic_splitter = SemanticChunker(
           embeddings=embeddings,
           breakpoint_threshold_type="percentile",
           breakpoint_threshold_amount=95
       )

       full_text = "\n".join([doc.page_content for doc in document])
       sementic_chunk_text = sementic_splitter.split_text(full_text)

       from langchain_core.documents import Document
       self.chunks = [
            Document(page_content=text, metadata={"page": 0, "source": config.PDF_PATH})
            for text in sementic_chunk_text
        ]

       self.chunk_texts = [chunk.page_content for chunk in self.chunks]

       self.metadatas = [chunk.metadata for chunk in self.chunks]

       self.db.add_documents(self.chunks, self.chunk_texts, self.metadatas)

       tokenized_chunks = [text.lower().split() for text in self.chunk_texts]
       self.bm25 = BM25Okapi(tokenized_chunks)

       print("rag engine has take advanced feature of sementic chunking-----")
       

    def hybrid_search(self, query, n_results=10, page_filter=None):
        """
        Hybrid search with optional page filter.
        page_filter: integer (e.g., 0 for page 1, 1 for page 2)
        """
        # 1. Vector Search with optional metadata filter
        where = {"page": page_filter} if page_filter is not None else None
        vector_docs = self.db.search(query, n_results=n_results, where=where)

        # 2. Keyword Search (BM25)
        # BM25 doesn't support metadata natively; we filter after.
        tokenized_query = query.lower().split()
        if page_filter is not None:
            # Filter chunk_texts by page_filter first
            filtered_texts = [
                text for text, meta in zip(self.chunk_texts, self.metadatas)
                if meta.get('page') == page_filter
            ]
            if not filtered_texts:
                bm25_docs = []
            else:
                # BM25 on filtered subset
                temp_bm25 = BM25Okapi([t.lower().split() for t in filtered_texts])
                bm25_docs = temp_bm25.get_top_n(tokenized_query, filtered_texts, n=n_results)
        else:
            bm25_docs = self.bm25.get_top_n(tokenized_query, self.chunk_texts, n=n_results)

        # 3. Combine and remove duplicates
        combined = list(set(vector_docs + bm25_docs))
        return combined

    def answer(self, query: str, page_filter=None) -> str:
        # 1. Get candidates with optional page filter
        candidate_chunks = self.hybrid_search(query, n_results=10, page_filter=page_filter)

        # 2. Rerank and get top 2
        best_chunks = self.reranker.rerank(query, candidate_chunks, top_k=2)

        # 3. Context
        context = "\n".join(best_chunks)

        # 4. Prompt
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