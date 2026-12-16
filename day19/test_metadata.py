from app.services.rag_engine import RAGEngine

print("Loading Advanced RAG Engine with Metadata Filtering...")
rag = RAGEngine()

# Test 1: Without filter (search all pages)
print("\n=== TEST 1: Search ALL pages ===")
query = "What happened in 1969?"
answer = rag.answer(query)
print(f"Query: {query}")
print(f"Answer: {answer}\n")

# Test 2: With page filter (only page 2 — Python index 1)
print("=== TEST 2: Search ONLY Page 2 ===")
answer_filtered = rag.answer(query, page_filter=1)
print(f"Query: {query} (Filtered to page 2)")
print(f"Answer: {answer_filtered}\n")

# Test 3: With page filter (only page 4 — Python index 3)
print("=== TEST 3: Search ONLY Page 4 ===")
query2 = "Which British computer scientist proposed the World Wide Web?"
answer_filtered2 = rag.answer(query2, page_filter=3)
print(f"Query: {query2} (Filtered to page 4)")
print(f"Answer: {answer_filtered2}\n")