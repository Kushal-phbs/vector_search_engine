from preprocess import preprocess
from vectorize import vectorize_documents
from search import search

# Load documents
docs = []
with open("data/documents.txt", "r") as f:
    for line in f:
        _, text = line.strip().split("|")
        docs.append(text)

# Preprocess documents
processed_docs = [" ".join(preprocess(doc)) for doc in docs]

# Vectorize
vectorizer, tfidf_matrix = vectorize_documents(processed_docs)

#  Welcome message
print("="*50)
print("MINI SEARCH ENGINE (Vector Space Model)")
print("="*50)
print("Instructions:")
print("- Type your search query and press Enter")
print("- Type 'exit' to quit the program")
print("="*50)

# Search loop
while True:
    query = input("\nEnter search query: ")

    # Exit
    if query.lower() in ["exit", "quit", "q"]:
        print("\nExiting search engine... 👋")
        break

    # Empty input check
    if not query.strip():
        print("Please enter a valid query.")
        continue

    # Process query
    processed_query = " ".join(preprocess(query))

    # Search
    results = search(processed_query, vectorizer, tfidf_matrix, docs)

    # Display results
    if not results:
        print("\nNo relevant results found.")
    else:
        print("\n Top Results:")
        for i, (doc, score) in enumerate(results[:3], start=1):
            print(f"{i}. {doc} (score: {score:.4f})")