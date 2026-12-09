import ollama
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("loading model----")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("model loaded")

client = chromadb.Client()


sapce_document = """
Space, the final frontier, has captivated human imagination for centuries. It is a vast, seemingly infinite expanse that stretches far beyond the boundaries of our home planet. Within this cosmic ocean lie billions of galaxies, each containing billions of stars, orbited by countless planets. The sheer scale of space is humbling, reminding us of our small, yet significant, place in the universe. It is a realm of extremes, from the violent birth of stars in nebulae to the mysterious, all-consuming darkness of black holes, holding the secrets to our own origins.

Our journey into space, once purely the stuff of science fiction, has become a testament to human ingenuity. From the first tentative satellite launches to the historic Apollo moon landings, we have taken our first steps off our planetary cradle. Today, robotic probes explore the far reaches of our solar system, rovers traverse the surface of Mars, and the International Space Station serves as a permanent human outpost in low Earth orbit. These endeavors are not just about exploration; they are about scientific discovery, technological innovation, and fostering international cooperation in the face of shared challenges.

The exploration of space is more than a quest for knowledge; it is essential to our future. Studying other planets helps us understand our own climate and the delicate balance of life on Earth. The challenges of spaceflight drive technological advancements that benefit our daily lives, from satellite communications to medical innovations. As we look toward the next great leaps—returning to the Moon and eventually sending humans to Mars—space remains the ultimate destination, a powerful source of inspiration and a necessary frontier for the long-term survival and prosperity of humanity.
"""

splitter = RecursiveCharacterTextSplitter(chunk_size = 100, chunk_overlap =20)

chunks = splitter.split_text(sapce_document)

embadding = model.encode(chunks).tolist()

collection = client.create_collection(name = "space_facts")

collection.add(
    ids = [f"id{i}" for i in range (len(chunks))],
    documents=chunks,
    embeddings=embadding

)
print("data stored----")

while True:
    query = input("ask questions about sapce (or 'quit') ")
    if query.lower() == "quit":
        break

    query_embed = model.encode([query]).tolist()

    results = collection.query(query_embeddings=query_embed, n_results=2)

    context = "\n".join(results['documents'][0])


    print("thinking-----")

    prompt = f"""You are an expert on space.


    context:
    {context}

    Question: {query}
    """


    response = ollama.chat(model='qwen2.5:0.5b', messages=[
        {'role': 'user', 'content': prompt}
    ])
    
    print(f"\nAnswer: {response['message']['content']}\n")
    print("-" * 50)


