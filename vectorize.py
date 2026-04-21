"""
vectorize.py — TF-IDF Vectorization Module
==========================================
LINEAR ALGEBRA CONCEPT: Linear Transformation
----------------------------------------------
TF-IDF vectorization is fundamentally a LINEAR TRANSFORMATION:

    T : R^|V| → R^|V|    (raw term counts → weighted term space)

Where |V| is the vocabulary size.

Formally, given the raw term-frequency matrix TF ∈ R^(n×|V|):

    TFIDF = TF × D_idf

where D_idf is a diagonal matrix with IDF weights on the diagonal.
  - D_idf[j,j] = log((1 + n) / (1 + df_j)) + 1   (sklearn's formula)
  - n          = number of documents
  - df_j       = number of docs containing term j

This is a linear map: each document vector v is scaled per-dimension
by the IDF weights. The transformation preserves the linear structure
(addition and scalar multiplication) of the underlying vector space.

QUERY TRANSFORMATION
--------------------
When we vectorize a query q:
    q_tfidf = transform(q)   ← applies the SAME D_idf matrix

This ensures the query lives in the EXACT same vector space as the
documents — a crucial property for meaningful cosine similarity.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def vectorize_documents(docs: list[str]):
    """
    Fit a TF-IDF vectorizer on the corpus and transform documents.

    The TfidfVectorizer internally computes:
        1. Term Frequency (TF)  — raw count matrix
        2. IDF weights          — diagonal scaling matrix D_idf
        3. TFIDF = TF × D_idf  — the final linear transformation

    Parameters
    ----------
    docs : list[str]
        Preprocessed document strings (tokens joined by spaces).

    Returns
    -------
    vectorizer : TfidfVectorizer
        Fitted vectorizer (stores vocabulary + IDF diagonal).
    tfidf_matrix : scipy.sparse matrix, shape (n_docs, vocab_size)
        The TF-IDF document matrix  [each row = one document vector].
    """
    vectorizer = TfidfVectorizer()

    # fit_transform = fit (learn D_idf) + transform (apply D_idf)
    # Result: sparse matrix of shape (n_docs, |V|)
    tfidf_matrix = vectorizer.fit_transform(docs)

    return vectorizer, tfidf_matrix


def get_custom_transformed_matrix(tfidf_matrix_dense: np.ndarray,
                                   scale_factor: float = 1.5) -> np.ndarray:
    """
    Apply a custom linear transformation to the TF-IDF matrix.

    LINEAR ALGEBRA CONCEPT: Custom Transformation Matrix
    -----------------------------------------------------
    We construct a simple diagonal transformation matrix W ∈ R^(|V|×|V|)
    that amplifies high-IDF terms (those with larger mean TF-IDF values).

    The transformation W is:
        W[j, j] = scale_factor   if mean_tfidf[j] > mean of all means
        W[j, j] = 1.0            otherwise

    The new document matrix is:
        M' = M × W

    This is a linear transformation: it stretches the coordinate axes for
    high-value terms, bringing semantically important dimensions "closer
    together" in the transformed space.

    Parameters
    ----------
    tfidf_matrix_dense : np.ndarray, shape (n_docs, vocab_size)
        Dense TF-IDF matrix.
    scale_factor : float
        Scaling value applied to high-importance term dimensions.

    Returns
    -------
    np.ndarray
        Transformed matrix M' after applying the custom weight matrix W.
    """
    vocab_size = tfidf_matrix_dense.shape[1]

    # Compute mean TF-IDF weight per term across all documents
    mean_weights = tfidf_matrix_dense.mean(axis=0)  # shape: (vocab_size,)

    # Build diagonal transformation matrix W
    global_mean = mean_weights.mean()
    diag_values = np.where(mean_weights > global_mean, scale_factor, 1.0)
    W = np.diag(diag_values)  # W ∈ R^(|V| × |V|)

    # Apply linear transformation: M' = M × W
    transformed = tfidf_matrix_dense @ W

    return transformed, W