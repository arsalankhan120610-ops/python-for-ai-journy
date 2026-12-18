from app.services.rag_engine import RAGEngine

print("Loading Semantic RAG Engine...")
rag = RAGEngine()

# Print first 2 chunks to see how they look
print("\n--- First 2 Semantic Chunks ---")
for i, c in enumerate(rag.chunk_texts[:2]):
    print(f"\nChunk {i+1}:\n{c[:300]}...")

# Test a query
query = "What happened in 1969?"
print(f"\nQuery: {query}")
answer = rag.answer(query)
print(f"Answer: {answer}")