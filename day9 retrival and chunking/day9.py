from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from sentence_transformers import SentenceTransformer

print("loading model-----------")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("model loaded------------")


client = chromadb.Client()

collection  = client.create_collection(name="rag_chunks")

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


splitter = RecursiveCharacterTextSplitter(chunk_size = 100, chunk_overlap = 20)

chunks = splitter.split_text()


