from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self):

        self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')


    def rerank(self, query:str, chunks:list, top_k: int = 2) -> list:
        """
        Reranks the chunks based on relevance to the query.
        Returns the top_k most relevant chunks.
        """
        if not chunks:
            return []

        # Create pairs of (query, chunk)
        pairs = [(query, chunk) for chunk in chunks]

        # Get relevance scores from the Cross-Encoder
        scores = self.model.predict(pairs)

        # Sort chunks by score (highest first)
        scored_chunks = sorted(zip(scores, chunks), reverse=True)

        # Return the top_k chunks
        return [chunk for score, chunk in scored_chunks[:top_k]]