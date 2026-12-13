import ollama
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader



print("loading model-----")

model = SentenceTransformer('all-MiniLM-L6-v2')

client = chromadb.Client()

print("model loaded")


loader = PyPDFLoader("day 12/history_of_the_internet_5_pages.pdf")

document = loader.load()

print("pdf loaded-----")

splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 25)

chunks = splitter.split_documents(document)

chunk_texts = [chunk.page_content for chunk in chunks]

embadding = model.encode(chunk_texts).tolist()

collection = client.create_collection(name = "internet_history")

collection.add(
    ids = [f"id{i}" for i in range (len(chunks))],

    documents=chunk_texts,

    embeddings=embadding
)


tokenised_chunk = [chunk.page_content.lower().split() for chunk in chunks]

bm25 = BM25Okapi(tokenised_chunk)



print("data stored and bm25 got stored---------")


def hybrid_search(query, n_results):

    query_embed = model.encode([query]).tolist()

    vector_results = collection.query(query_embeddings=query_embed, n_results=n_results)

    vector_docs = vector_results['documents'][0]


    tokenized_query = query.lower().split()


    bm25_docs = bm25.get_top_n(tokenized_query, chunk_texts, n=n_results)

    combined = list(set(bm25_docs + vector_docs))


    return combined





query = "What happened in 1969?"
print(f"Query: {query}\n")

results = hybrid_search(query, n_results=2)

for i, res in enumerate(results):
    print(f"--- Result {i+1} ---")
    print(res)
    print("-" * 30)



    


while True:
    query = input("Ask a question about the internet (or 'quit'): ")
    if query.lower() == 'quit':
        break

    
    combined_chunks = hybrid_search(query, n_results=2)
    
    
    context = "\n".join(combined_chunks)
    
    
    print("Thinking...")
    prompt = f"""You are a helpful assistant. Use ONLY the context below to answer the question. 
    If the answer is not in the context, say "I don't know based on the document."

    Context:
    {context}

    Question: {query}
    """
    

    response = ollama.chat(model='qwen2.5:0.5b', messages=[
        {'role': 'user', 'content': prompt}
    ])
    
    print(f"\nAnswer: {response['message']['content']}\n")
    print("-" * 50)