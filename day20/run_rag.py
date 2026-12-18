import json
from app.services.rag_engine import RAGEngine
from eval_dataset import TEST_QUESTIONS


print('rag engine loading----')

rag = RAGEngine()

results = []

for q in TEST_QUESTIONS:
    print(f"proccessing {q}")

    answer = rag.answer(q)

    candidate = rag.hybrid_search(q, n_results=5)

    best = rag.reranker.rerank(q, candidate, top_k=2)


    results.append({
        "question": q,

        "answer": answer,

        "context": best
        
        
        
        })


    print(f"answer {answer[:100]}.....")


with open ("rag_results.json", "w") as f:

        json.dump(results, f, indent=2)




print("saved results to rag_results.json-------")





