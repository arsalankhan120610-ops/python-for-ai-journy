import json
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from langchain_ollama import ChatOllama
from ragas.llms import LangchainLLMWrapper
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper

# 1. Configure RAGAS to use local Ollama + local embeddings
judge_llm = ChatOllama(model="qwen2.5:0.5b")
ragas_llm = LangchainLLMWrapper(judge_llm)

local_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
ragas_embeddings = LangchainEmbeddingsWrapper(local_embeddings)

# 2. Load RAG results
with open("rag_results.json", "r") as f:
    results = json.load(f)

# 3. Prepare data
data = {
    "question": [r["question"] for r in results],
    "answer": [r["answer"] for r in results],
    "contexts": [r["context"] for r in results],
    "ground_truth": [
        "A RAG system is a retrieval-augmented generation system that combines information retrieval with a generative AI model.",
        "In 1969, ARPANET's first connections were established, and a team at UCLA attempted to send the word LOGIN.",
        "Tim Berners-Lee proposed the World Wide Web in 1989.",
        "The document is about the history of the internet, from early computer networks to the modern connected world.",
        "The internet provides communication, education, business, information, and research benefits."
    ]
}

dataset = Dataset.from_dict(data)

# 4. Run evaluation with local LLM and local embeddings
print("Running RAGAS evaluation...")
result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision],
    llm=ragas_llm,
    embeddings=ragas_embeddings
)

print("\n=== RAGAS Evaluation Scores ===")
print(result)