import chromadb
import ollama
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("loading model------")
model = SentenceTransformer('all-MiniLM-L6-v2')
print('model loaded')

client = chromadb.Client()

loader = PyPDFLoader("day 11/my_document.pdf")

document = loader.load()


splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 20)

chunks = splitter.split_documents(document)

chunk_text = [chunk.page_content  for chunk in chunks]


embadding = model.encode(chunk_text).tolist()

collection = client.create_collection(name = "internet_history")

collection.add(
    ids = [f"id{i}" for i in range (len(chunks))],

    documents=chunk_text,
    embeddings=embadding
)

print("document stored")

while True:
    query = input("ask question about internet history (or 'quit')")
    if query.lower() == "quit":
        break

    query_embed = model.encode([query]).tolist()

    results = collection.query(query_embeddings=query_embed, n_results=3)

    context = "\n".join(results['documents'][0])


    prompt = f"""You are a helpful assistant. Use ONLY the context below to answer the question. 
If the answer is not in the context, say "I don't know based on the document."


    context:
    {context}

    Question: {query}
"""


    response = ollama.chat(model='qwen2.5:0.5b', messages=[
        {'role': 'user', 'content': prompt}
    ])
    
    print(f"\nAnswer: {response['message']['content']}\n")
    print("-" * 50)
