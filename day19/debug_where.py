from app.services.rag_engine import RAGEngine

print("Loading...")
rag = RAGEngine()

query = "Who invented the World Wide Web?"
page_filter = 3

# 1. Check: Is the chunk in the raw chunk_texts?
print("=== 1. Raw chunks with 'Tim Berners-Lee' ===")
found_raw = False
for i, text in enumerate(rag.chunk_texts):
    if "Tim Berners-Lee" in text:
        print(f"Found in raw chunk {i}, page={rag.metadatas[i]['page']}")
        found_raw = True
if not found_raw:
    print("NOT FOUND in raw chunks!")

# 2. Check: Is it in ChromaDB filtered search?
print("\n=== 2. ChromaDB filtered search ===")
where = {"page": page_filter}
vector_docs = rag.db.search(query, n_results=10, where=where)
found_vector = any("Tim Berners-Lee" in doc for doc in vector_docs)
print(f"Vector results: {len(vector_docs)}")
print(f"Contains Tim Berners-Lee? {found_vector}")
for doc in vector_docs:
    if "Tim Berners-Lee" in doc:
        print("Found in vector:", doc[:150])

# 3. Check: Is it in combined hybrid_search?
print("\n=== 3. Combined hybrid_search ===")
combined = rag.hybrid_search(query, n_results=10, page_filter=page_filter)
found_combined = any("Tim Berners-Lee" in doc for doc in combined)
print(f"Combined results: {len(combined)}")
print(f"Contains Tim Berners-Lee? {found_combined}")

# 4. Check: Is it in Reranker output?
print("\n=== 4. After Reranker ===")
best = rag.reranker.rerank(query, combined, top_k=2)
found_rerank = any("Tim Berners-Lee" in doc for doc in best)
print(f"Reranker results: {len(best)}")
print(f"Contains Tim Berners-Lee? {found_rerank}")
for doc in best:
    print("Best:", doc[:150])