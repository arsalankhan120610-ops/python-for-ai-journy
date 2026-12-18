import chromadb
from sentence_transformers import SentenceTransformer
from app.core  import config

class VectorDatabase:

    def __init__(self):

        self.model = SentenceTransformer(config.EMBEDDING_MODEL)

        self.client = chromadb.Client()

        self.collection = self.client.create_collection(name = config.COLLECTION_NAME)



    def add_documents(self, chunks, chunk_texts, metadatas ):
        """Stores chunks + their embeddings + their metadata in ChromaDB.
        """


        embadding = self.model.encode(chunk_texts).tolist()


        self.collection.add(
            ids = [f"id{i}" for i in range (len(chunks))],
            documents=chunk_texts,
            embeddings=embadding,
            metadatas=metadatas
        )

    def search(self, query, n_results =2, where = None):
        """ Searches for relevant chunks.
        If 'where' is provided, filters the results by metadata.
        Example: where={"page": 0}
        """


        query_embed = self.model.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embed,
            n_results=n_results,
            where=where

        )

        return results['documents'][0]