"""
search.py — Cosine Similarity Search Module
============================================
LINEAR ALGEBRA CONCEPT: Inner Product & Vector Similarity
----------------------------------------------------------
We rank documents by their geometric closeness to the query vector
using COSINE SIMILARITY:

    cos(θ) = (q · d) / (‖q‖ × ‖d‖)

Where:
  - q  = query TF-IDF vector ∈ R^|V|
  - d  = document TF-IDF vector ∈ R^|V|
  - ·  = dot product (inner product in Euclidean space)
  - ‖·‖ = L2 (Euclidean) norm

Key insight: cosine similarity is ANGLE-based, not magnitude-based.
A short document and a long document that use the same terms in the
same proportions will score cos(θ) = 1.0 (perfectly similar).

RANGE: cos(θ) ∈ [0, 1] for TF-IDF (all weights ≥ 0).
  - 1.0 → identical direction (perfect relevance)
  - 0.0 → orthogonal vectors (no shared terms)
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def search(query: str, vectorizer, tfidf_matrix, docs: list[str],
           threshold: float = 0.05) -> list[tuple]:
    """
    Transform query into TF-IDF space and rank documents by cosine similarity.

    Parameters
    ----------
    query : str
        Preprocessed query string (tokens joined by spaces).
    vectorizer : TfidfVectorizer
        Fitted vectorizer (must be the one used on the document corpus).
    tfidf_matrix : sparse matrix, shape (n_docs, vocab_size)
        Document TF-IDF matrix.
    docs : list[str]
        Original (unprocessed) document strings for display.
    threshold : float
        Minimum cosine similarity score to include in results.

    Returns
    -------
    list[tuple(str, float)]
        List of (document_text, similarity_score) sorted descending.
    """
    # Step 1 — Transform query using the SAME D_idf learned during fit_transform
    #           This places the query vector in the identical vector space as docs
    query_vec = vectorizer.transform([query])   # shape: (1, vocab_size)

    # Step 2 — Compute cosine similarity between query and every document
    #           similarity[i] = cos(θ) between query_vec and tfidf_matrix[i]
    similarity = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # Step 3 — Sort indices by descending similarity (most relevant first)
    ranked_indices = similarity.argsort()[::-1]

    # Step 4 — Filter by threshold and collect results
    results = []
    for idx in ranked_indices:
        if similarity[idx] > threshold:
            results.append((docs[idx], float(similarity[idx])))

    return results


def search_with_matrix(query_vec_dense: np.ndarray,
                        doc_matrix_dense: np.ndarray,
                        docs: list[str],
                        threshold: float = 0.05) -> list[tuple]:
    """
    Generic cosine-similarity search on arbitrary dense numpy matrices.

    Used for SVD-reduced search and custom-transformation search,
    where the matrix is no longer the raw TF-IDF sparse matrix.

    Parameters
    ----------
    query_vec_dense : np.ndarray, shape (1, k)
        Query vector in the reduced/transformed space.
    doc_matrix_dense : np.ndarray, shape (n_docs, k)
        Document matrix in the same reduced/transformed space.
    docs : list[str]
        Original document strings for display.
    threshold : float
        Minimum similarity to include.

    Returns
    -------
    list[tuple(str, float)]
        Ranked (document, score) pairs.
    """
    # Cosine similarity: dot product of unit-normalized vectors
    similarity = cosine_similarity(query_vec_dense, doc_matrix_dense).flatten()
    ranked_indices = similarity.argsort()[::-1]

    results = []
    for idx in ranked_indices:
        if similarity[idx] > threshold:
            results.append((docs[idx], float(similarity[idx])))

    return results