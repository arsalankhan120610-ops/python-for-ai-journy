import ollama
import chromadb
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


print("model loading-----")
model = SentenceTransformer('all-MiniLM-L6-v2')

client = chromadb.Client()

print("model loaded-----")


loader = PyPDFLoader("internet_history.pdf")

document = loader.load()

print("pdf loaded-----")


splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)

chunks = splitter.split_documents(document)

chunk_texts = [chunk.page_content for chunk in chunks]

embadding = model.encode(chunk_texts).tolist()

collection = client.create_collection(name= "internet_history")

collection.add(
    ids = [f"id{i}" for i in range (len(chunks))],

    documents=chunk_texts,

    embeddings=embadding
)



tokenized_chunks = [chunk.lower().split() for chunk in chunk_texts]

bm25 = BM25Okapi(tokenized_chunks)


print("document stored and bm25 get setup-----")


def hybrid_search(query, n_results=2):
    
    query_embed = model.encode([query]).tolist()

    vector_results = collection.query(query_embeddings=query_embed, n_results=n_results)

    vector_docs = vector_results['documents'][0]


    tokenized_query = query.lower().split()

    bm25_docs = bm25.get_top_n(tokenized_query, chunk_texts, n=n_results)


    combined = list(set(vector_docs + bm25_docs))

    return combined


print("rag system is ready------")

app = FastAPI()

class ChatRequest(BaseModel):
    question: str


@app.post("/chat")

def chat(request: ChatRequest):
    query = request.question

    combined_chunks = hybrid_search(query, n_results=2)

    context = "\n".join(combined_chunks)
    
    prompt = f"""You are a helpful assistant. Use ONLY the context below to answer the question. 
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question: {query}
"""
    
    response = ollama.chat(model='qwen2.5:0.5b', messages=[
        {'role': 'user', 'content': prompt}
    ])
    
    answer = response['message']['content']
    
    return {
        "question": query,
        "answer": answer
    }



