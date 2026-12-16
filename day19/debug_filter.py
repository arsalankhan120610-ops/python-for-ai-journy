from app.services.rag_engine import RAGEngine

rag = RAGEngine()

query = "Who invented the World Wide Web?"
page_filter = 3

# 1. Check ChromaDB vector search with filter
print("=== ChromaDB Filtered Search ===")
where = {"page": page_filter}
vector_results = rag.db.search(query, n_results=5, where=where)
print(f"Vector results count: {len(vector_results)}")
for r in vector_results:
    print(f" - {r[:100]}...")

# 2. Check BM25 filtered
print("\n=== BM25 Filtered Search ===")
filtered_texts = [text for text, meta in zip(rag.chunk_texts, rag.metadatas) if meta.get('page') == page_filter]
print(f"Filtered texts count: {len(filtered_texts)}")
if filtered_texts:
    from rank_bm25 import BM25Okapi
    temp_bm25 = BM25Okapi([t.lower().split() for t in filtered_texts])
    bm25_docs = temp_bm25.get_top_n(query.lower().split(), filtered_texts, n=5)
    print(f"BM25 results count: {len(bm25_docs)}")
    for r in bm25_docs[:3]:
        print(f" - {r[:100]}...")