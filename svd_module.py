"""
svd_module.py — Latent Semantic Analysis (LSA) Module
======================================================
LINEAR ALGEBRA CONCEPT: Dimensionality Reduction (SVD)
------------------------------------------------------
Standard TF-IDF search suffers from the "synonymy" problem: if you search 
for "CPU", you won't find a document about "processors" unless the exact 
word "CPU" is present.

Singular Value Decomposition (SVD) solves this by decomposing the TF-IDF 
matrix M (Docs x Terms) into:

    M ≈ U Σ V^T

Where:
  - U   : Documents related to "latent concepts"
  - Σ   : Diagonal matrix showing the strength of each concept
  - V^T : Terms related to "latent concepts"

By keeping only the top-k singular values (Truncated SVD), we project 
the documents into a lower-dimensional "concept space." Documents that 
share similar patterns of words (even if not identical words) will end 
up close together in this k-dimensional space.
"""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


class LSASearchEngine:
    def __init__(self, n_components: int = 10):
        """
        Initialize the LSA engine with a target number of latent concepts (k).
        """
        self.n_components = n_components
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.doc_concept_matrix = None

    def fit_transform(self, tfidf_matrix):
        """
        Run SVD on the document matrix to learn the concept space.
        
        This computes the projection of every document onto the top-k 
        singular vectors.
        """
        # doc_concept_matrix is U * Σ restricted to k dimensions
        self.doc_concept_matrix = self.svd.fit_transform(tfidf_matrix)
        return self.doc_concept_matrix

    def search(self, query_tfidf_sparse, docs: list[str], threshold: float = 0.05):
        """
        Project a query into the concept space and rank documents.
        """
        # Step 1: Project query into k-dim space: q_k = q * V
        query_concept = self.svd.transform(query_tfidf_sparse)

        # Step 2: Compute cosine similarity in the reduced space
        similarities = cosine_similarity(query_concept, self.doc_concept_matrix).flatten()

        # Step 3: Rank and filter
        ranked_indices = similarities.argsort()[::-1]
        results = []
        for idx in ranked_indices:
            if similarities[idx] > threshold:
                results.append((docs[idx], float(similarities[idx])))
        
        return results

    def print_summary(self):
        """Print how much 'information' (variance) we kept after reduction."""
        total_variance = self.svd.explained_variance_ratio_.sum()
        print(f"  [SVD Summary]")
        print(f"    Reduced dimensions    : {self.n_components}")
        print(f"    Variance explained    : {total_variance * 100:.2f}%")

    def print_top_terms(self, vectorizer, n_terms: int = 5):
        """
        Show which words define each 'latent concept' (the V matrix).
        Educates the user on what the AI 'thinks' these topics are about.
        """
        terms = vectorizer.get_feature_names_out()
        print(f"\n  [Latent Concepts - Top Terms]")
        for i, comp in enumerate(self.svd.components_):
            # comp[j] is the weight of term j in concept i
            top_term_indices = comp.argsort()[::-1][:n_terms]
            top_terms = [terms[idx] for idx in top_term_indices]
            print(f"    Concept {i:2}: {', '.join(top_terms)}")


def compare_search_results(tfidf_results, svd_results, top_n: int = 5):
    """
    Print a side-by-side comparison of TF-IDF vs SVD rankings.
    """
    SEP = "-" * 80
    print(f"\n{SEP}")
    print(f"{'#':<3} | {'TF-IDF (Keyword Match)':<35} | {'SVD (Semantic LSA)':<35}")
    print(SEP)

    # Pad shorter list with None placeholders
    max_len = max(len(tfidf_results), len(svd_results))
    limit = min(max_len, top_n)

    for i in range(limit):
        t_doc = tfidf_results[i][0][:32] + "..." if i < len(tfidf_results) else "---"
        s_doc = svd_results[i][0][:32] + "..." if i < len(svd_results) else "---"
        
        t_score = f"{tfidf_results[i][1]:.3f}" if i < len(tfidf_results) else "n/a"
        s_score = f"{svd_results[i][1]:.3f}" if i < len(svd_results) else "n/a"

        print(f"{i+1:<3} | {t_doc:<35} ({t_score}) | {s_doc:<35} ({s_score})")
    print(SEP)