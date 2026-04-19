from sklearn.feature_extraction.text import TfidfVectorizer

def vectorize_documents(docs):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(docs)
    return vectorizer, tfidf_matrix