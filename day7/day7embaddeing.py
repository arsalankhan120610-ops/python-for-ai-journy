from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


print("loading model")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("model loaded -----")


facts = [
    "Paris is the capital of France.",
    "Python is a programming language.",
    "Water boils at 100 degrees Celsius.",
    "The Earth revolves around the Sun.",
    "Mount Everest is the tallest mountain."
]


facts_embadding = model.encode(facts)


while True:
    query = input("ask a question (or type 'quit' to exit): ")


    if query.lower() == "quit":
        print("goodbye")

        break

    query_embadding = model.encode([query])


    similarities = cosine_similarity(query_embadding, facts_embadding)[0]

    best_index = np.argmax(similarities)


    print(f"best match {facts[best_index]}")
    print(f"score {similarities[best_index]:.4f}")
