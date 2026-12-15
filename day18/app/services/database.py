# day17/app/services/database.py
import chromadb
from sentence_transformers import SentenceTransformer
from app.core import config

class VectorDatabase:
    def __init__(self):
        # Load the embedding model from config
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)
        
        # Create ChromaDB client and collection
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(name=config.COLLECTION_NAME)

    def add_documents(self, chunks, chunk_texts):
        # Convert text chunks to embeddings
        embeddings = self.model.encode(chunk_texts).tolist()
        
        # Store in ChromaDB
        self.collection.add(
            ids=[f"id{i}" for i in range(len(chunks))],
            documents=chunk_texts,
            embeddings=embeddings
        )

    def search(self, query, n_results=2):
        # Convert query to embedding
        query_embed = self.model.encode([query]).tolist()
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=query_embed,
            n_results=n_results
        )
        return results['documents'][0]