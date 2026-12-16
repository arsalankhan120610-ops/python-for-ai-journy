from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self):
        self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    def rerank(self, query: str, chunks: list, top_k: int = 2) -> list:
        if not chunks:
            return[]

        pairs = [(query, chunk) for chunk in chunks]
        scores = self.model.predict(pairs)
        scored_chunks = sorted(zip(scores, chunks), reverse=True)
        return [chunk for score, chunk in scored_chunks[:top_k]]