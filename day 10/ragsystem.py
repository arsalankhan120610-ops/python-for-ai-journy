import ollama
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter



print("model loading------")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("model loaded")


client = chromadb.Client()


documents = """
Mars is the fourth planet from the Sun. It is often called the "Red Planet" 
because of its reddish appearance, caused by iron oxide (rust) on its surface.
Mars has two small moons named Phobos and Deimos. 

The atmosphere of Mars is very thin, composed mostly of carbon dioxide. 
Because the atmosphere is so thin, liquid water cannot exist on the surface. 
However, scientists have found evidence of ancient riverbeds and polar ice caps.

Human exploration of Mars is the next big step for space agencies. 
NASA plans to send humans to Mars in the 2030s. A trip to Mars takes about 7 months.
"""
splitter = RecursiveCharacterTextSplitter(chunk_size = 100, chunk_overlap = 20)

chunks = splitter.split_text(documents)

embadding = model.encode(chunks).tolist()

collection = client.create_collection(name = "mars_facts")

collection.add( 
    ids = [f"id{i}" for i in range (len(chunks))],
    documents=chunks,
    embeddings=embadding
)


print("documents stored")

while True:
    query  = input("ask a quesion on mars (or 'quit')")
    if query.lower() == "quit":
        break

    query_embed = model.encode([query]).tolist()

    results = collection.query(query_embeddings=query_embed, n_results=3)

    context = "\n".join(results['documents'][0])


    print("thinking -----")

    prompt =  f"""You are a helpful assistant. Use the context below to answer the question.

    context:
    {context}


    Question: {query}
   """
    response = ollama.chat(model='qwen2.5:0.5b', messages=[
        {'role': 'user', 'content': prompt}
    ])
    
    print(f"\nAnswer: {response['message']['content']}\n")
    print("-" * 50)
