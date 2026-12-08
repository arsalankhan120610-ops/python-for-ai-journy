import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load model and client
model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.Client()
collection = client.create_collection(name="rag_chunks")

# 2. Our long text
text = """
Artificial intelligence is transforming the world. 
Machine learning models can now predict weather patterns with high accuracy. 
Deep learning, a subset of machine learning, uses neural networks with many layers. 
These networks are inspired by the human brain. 
RAG (Retrieval-Augmented Generation) is a technique that combines information retrieval with text generation. 
It allows LLMs to answer questions based on specific documents. 
Vector databases like ChromaDB store embeddings of text chunks. 
This makes searching through millions of documents incredibly fast. 
"""

# 3. Split the text
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = splitter.split_text(text)

# 4. Embed and store
embeddings = model.encode(chunks).tolist()
ids = [f"chunk{i+1}" for i in range(len(chunks))] # Generates chunk1, chunk2...

collection.add(
    ids=ids,
    documents=chunks,
    embeddings=embeddings
)

print(f"Successfully stored {len(chunks)} chunks in ChromaDB!\n")

# 5. Query 1: Vector Databases
query1 = "How do vector databases store text?"
query1_embed = model.encode([query1]).tolist()
results1 = collection.query(query_embeddings=query1_embed, n_results=1)

print(f"Query: {query1}")
print(f"Best Match: {results1['documents'][0][0]}\n")

# 6. Query 2: RAG
query2 = "What is RAG?"
query2_embed = model.encode([query2]).tolist()
results2 = collection.query(query_embeddings=query2_embed, n_results=1)

print(f"Query: {query2}")
print(f"Best Match: {results2['documents'][0][0]}")