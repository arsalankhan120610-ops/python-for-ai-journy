# day20/eval_dataset.py

# These are the questions we will test our RAG system on.
# You can add more questions based on your PDF.
TEST_QUESTIONS = [
    "What is a RAG system?",
    "What happened in 1969?",
    "Who invented the World Wide Web?",
    "What is the main topic of this document?",
    "What are the benefits of the internet?"
]

# These are the ground-truth answers (what we EXPECT the RAG to say).
# For a real evaluation, you should read your PDF and write correct answers.
GROUND_TRUTH = [
    "A RAG system is a retrieval-augmented generation system that combines information retrieval with a generative AI model.",
    "In 1969, ARPANET's first connections were established, and a team at UCLA attempted to send the word LOGIN.",
    "Tim Berners-Lee proposed the World Wide Web in 1989.",
    "The document is about the history of the internet, from early computer networks to the modern connected world.",
    "The internet provides communication, education, business, information, and research benefits."
]