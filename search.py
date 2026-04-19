from sklearn.metrics.pairwise import cosine_similarity

def search(query, vectorizer, tfidf_matrix, docs):
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, tfidf_matrix).flatten()

    ranked_indices = similarity.argsort()[::-1]

    results = []
    for idx in ranked_indices:
        if similarity[idx] > 0.1:   # filter here
            results.append((docs[idx], similarity[idx]))

    return results