import chromadb
from sentence_transformers import SentenceTransformer

print("loading model")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("model loaded")


client = chromadb.PersistentClient(path="./resume_db")

collection = client.get_or_create_collection(name="my_databases")


my_resume = [
    "I am an expert in Python programming.",

    "I have built RAG systems using ChromaDB and SentenceTransformers.",

    "I know how to train machine learning models with Scikit-Learn."
]

embadding = model.encode(my_resume).tolist()

collection.add(
    ids=["doc1", "doc2", "doc3"],
    documents=my_resume,
    embeddings=embadding
)


query = "What is the candidate's experience with databases?"


query_embadding = model.encode([query]).tolist()

results = collection.query(
    query_embeddings=query_embadding,
    n_results=1 
)


print(f"Query: {query}")
print(f"Best Match: {results['documents'][0][0]}")


