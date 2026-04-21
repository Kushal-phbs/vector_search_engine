"""
main.py -- Enhanced Vector Space Search Engine
===============================================
Integrates all linear algebra modules:

  +----------------------------------------------------------+
  |  preprocess.py     ->  Text cleaning & tokenization      |
  |  vectorize.py      ->  TF-IDF (linear transformation)    |
  |  search.py         ->  Cosine similarity ranking         |
  |  svd_module.py     ->  Truncated SVD / LSA search        |
  |  linear_systems.py ->  Gaussian elimination solver       |
  +----------------------------------------------------------+

CLI Modes
---------
  [1] Standard search   -- original TF-IDF cosine similarity
  [2] SVD search        -- Latent Semantic Analysis (LSA)
  [3] Compare mode      -- side-by-side TF-IDF vs SVD
  [4] Linear systems    -- Gaussian elimination demo
  [5] Linear transform  -- custom transformation matrix demo
  [exit]                -- quit
"""

import sys
import numpy as np

from preprocess import preprocess
from vectorize import vectorize_documents, get_custom_transformed_matrix
from search import search, search_with_matrix
from svd_module import LSASearchEngine, compare_search_results
from linear_systems import demo_term_weight_inference, demo_document_ranking_system

SEP  = "-" * 60
SEP2 = "=" * 60


# =============================================================================
#  HELPERS
# =============================================================================

def load_documents(path: str = "data/documents.txt"):
    """
    Load documents from a pipe-delimited file: id|text

    Returns
    -------
    raw_docs : list[str]       Original document strings (for display).
    processed_docs : list[str] Preprocessed token strings (for vectorization).
    """
    raw_docs, processed_docs = [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            _, text = line.split("|", 1)
            raw_docs.append(text)
            processed_docs.append(" ".join(preprocess(text)))
    return raw_docs, processed_docs


def print_results(results: list, label: str = "Results", top_n: int = 5):
    """Pretty-print ranked search results."""
    if not results:
        print(f"\n  No relevant results found.")
        return
    print(f"\n  {SEP}")
    print(f"  {label}")
    print(f"  {SEP}")
    for i, (doc, score) in enumerate(results[:top_n], 1):
        bar = "#" * int(score * 20)
        print(f"  {i}. [{score:.4f}] {bar}")
        print(f"     {doc}")
    print(f"  {SEP}")


def print_banner():
    print(f"\n{SEP2}")
    print("   ENHANCED VECTOR SPACE SEARCH ENGINE")
    print("   Linear Algebra Edition -- TF-IDF + SVD + Gaussian Elim.")
    print(SEP2)
    print("  [1] Standard Search     (TF-IDF + Cosine Similarity)")
    print("  [2] SVD / LSA Search    (Latent Semantic Analysis)")
    print("  [3] Compare Results     (TF-IDF vs SVD side-by-side)")
    print("  [4] Linear Systems Demo (Gaussian Elimination)")
    print("  [5] Linear Transform    (Custom Weight Matrix Demo)")
    print("  [exit]                  Quit")
    print(SEP2)


# =============================================================================
#  STARTUP -- Build all models once
# =============================================================================

print("\n  Loading and preprocessing corpus...")
raw_docs, processed_docs = load_documents("data/documents.txt")
print(f"  OK  {len(raw_docs)} documents loaded.")

# -- TF-IDF vectorization (linear transformation: TF -> TF-IDF space) --------
print("  Building TF-IDF matrix (Linear Transformation)...")
vectorizer, tfidf_matrix = vectorize_documents(processed_docs)
tfidf_dense = tfidf_matrix.toarray()   # Dense for numpy operations
print(f"  OK  TF-IDF matrix shape: {tfidf_matrix.shape}  "
      f"(docs x vocabulary)")

# -- SVD / LSA model ----------------------------------------------------------
n_components = min(10, len(raw_docs) - 1)   # can't exceed n_docs - 1
print(f"  Building SVD model (k={n_components} latent concepts)...")
lsa = LSASearchEngine(n_components=n_components)
lsa.fit_transform(tfidf_matrix)
lsa.print_summary()
lsa.print_top_terms(vectorizer, n_terms=5)

# -- Custom linear transformation ---------------------------------------------
print("  Applying custom linear transformation (weight scaling)...")
tfidf_transformed, W = get_custom_transformed_matrix(tfidf_dense,
                                                       scale_factor=1.5)
print(f"  OK  Custom transformation matrix W: shape {W.shape}")

print("\n  All models ready.")
print_banner()


# =============================================================================
#  MAIN SEARCH LOOP
# =============================================================================

while True:
    try:
        mode = input("\n  Select mode [1/2/3/4/5/exit]: ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print("\n\n  Exiting...")
        sys.exit(0)

    # -- Exit -----------------------------------------------------------------
    if mode in ("exit", "quit", "q"):
        print("\n  Exiting search engine...")
        break

    # -- Mode 4: Gaussian Elimination Demo ------------------------------------
    if mode == "4":
        print(f"\n{SEP2}")
        print("  LINEAR SYSTEMS DEMO -- GAUSSIAN ELIMINATION")
        print(SEP2)
        print("\n  Choose demo:")
        print("  [a] Toy term-weight inference (3x3 hand-crafted system)")
        print("  [b] Corpus-derived linear system (from TF-IDF matrix)")
        sub = input("  Enter [a/b]: ").strip().lower()
        if sub == "a":
            demo_term_weight_inference(verbose=True)
        elif sub == "b":
            demo_document_ranking_system(tfidf_dense, raw_docs, verbose=True)
        else:
            print("  Invalid option.")
        continue

    # -- Mode 5: Linear Transformation Demo -----------------------------------
    if mode == "5":
        print(f"\n{SEP2}")
        print("  LINEAR TRANSFORMATION DEMO")
        print(SEP2)
        print("\n  TF-IDF is a linear transformation T : R^|V| -> R^|V|")
        print(f"  Vocabulary size       : {tfidf_dense.shape[1]} dimensions")
        print(f"  Number of documents   : {tfidf_dense.shape[0]}")
        print(f"\n  Custom weight matrix W in R^({W.shape[0]}x{W.shape[1]}):")
        print(f"  Diagonal entries range: [{W.diagonal().min():.2f}, "
              f"{W.diagonal().max():.2f}]")
        print(f"  High-value dims amplified by 1.5x (emphasise key terms)")

        nnz = np.where(tfidf_dense[0] > 0)[0][:8]
        print(f"\n  Original TF-IDF  -- sample doc 0 (first 8 nonzero dims):")
        print(f"  dims {nnz}: {tfidf_dense[0][nnz].round(4)}")

        print(f"\n  After transformation M' = M x W -- same doc 0:")
        print(f"  dims {nnz}: {tfidf_transformed[0][nnz].round(4)}")

        print(f"\n  Query projection demo:")
        try:
            q = input("  Enter a query to transform: ").strip()
        except (KeyboardInterrupt, EOFError):
            continue
        if q:
            proc_q = " ".join(preprocess(q))
            q_vec = vectorizer.transform([proc_q]).toarray()
            q_transformed = q_vec @ W
            print(f"  Original query vector L2-norm  : "
                  f"{np.linalg.norm(q_vec):.6f}")
            print(f"  Transformed query L2-norm      : "
                  f"{np.linalg.norm(q_transformed):.6f}")
            print(f"  (norm increases because key-term dims were amplified)")
            results = search_with_matrix(q_transformed, tfidf_transformed,
                                          raw_docs)
            print_results(results, label="Custom-Transform Search Results")
        continue

    # -- Modes 1, 2, 3 -- need a query ----------------------------------------
    if mode not in ("1", "2", "3"):
        print("  Invalid option. Choose 1-5 or type 'exit'.")
        continue

    try:
        query = input("  Enter search query: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n  Exiting...")
        break

    if not query:
        print("  Please enter a non-empty query.")
        continue

    processed_query = " ".join(preprocess(query))
    if not processed_query:
        print("  Query reduced to nothing after preprocessing (all stopwords?).")
        continue

    query_tfidf_sparse = vectorizer.transform([processed_query])

    # -- Mode 1: Standard TF-IDF Search ---------------------------------------
    if mode == "1":
        results = search(processed_query, vectorizer, tfidf_matrix, raw_docs)
        print_results(results, label="TF-IDF Cosine Similarity Results")

    # -- Mode 2: SVD / LSA Search --------------------------------------------
    elif mode == "2":
        results = lsa.search(query_tfidf_sparse, raw_docs)
        print_results(results, label=f"SVD/LSA Results  (k={n_components})")
        print(f"\n  HOW SVD HELPS:")
        print(f"  The query was projected into {n_components}-dim concept space.")
        print(f"  Semantically related docs score higher even without exact")
        print(f"  keyword overlap -- this is Latent Semantic Analysis (LSA).")

    # -- Mode 3: Side-by-side Comparison -------------------------------------
    elif mode == "3":
        tfidf_results = search(processed_query, vectorizer,
                                tfidf_matrix, raw_docs)
        svd_results   = lsa.search(query_tfidf_sparse, raw_docs)

        compare_search_results(tfidf_results, svd_results, top_n=5)

        print("\n  TF-IDF detail:")
        print_results(tfidf_results,
                      label="TF-IDF -- Full Ranked List", top_n=5)
        print("\n  SVD / LSA detail:")
        print_results(svd_results,
                      label=f"SVD (k={n_components}) -- Full Ranked List",
                      top_n=5)