from app.services.rag_engine import RAGEngine

print("Loading RAG Engine...")
rag = RAGEngine()

print("\nPage numbers in metadata:")
pages = set(meta['page'] for meta in rag.metadatas)
print(sorted(pages))

print("\nFinding 'Tim Berners-Lee':")
for i, text in enumerate(rag.chunk_texts):
    if "Tim Berners-Lee" in text:
        print(f"Found in chunk {i}, page={rag.metadatas[i]['page']}")
        print(text[:200])
        print("-" * 50)