from app.services.rag_engine import RAGEngine

print("Loading Advanced RAG Engine...")
rag = RAGEngine()

query = "Which year did Tim Berners-Lee propose the World Wide Web?"

# Debug: show candidates and reranked
candidates = rag.hybrid_search(query, n_results=10)
print(f"\nCandidates: {len(candidates)}")
for i, c in enumerate(candidates[:5]):
    print(f"Candidate {i+1}: {c[:150]}...")

best = rag.reranker.rerank(query, candidates, top_k=2)
print(f"\nTop 2 after Reranking:")
for i, c in enumerate(best):
    print(f"Best {i+1}: {c[:150]}...")

# Now get the answer
print(f"\nQuery: {query}")
answer = rag.answer(query)
print(f"\nAnswer: {answer}")