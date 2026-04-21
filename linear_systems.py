"""
linear_systems.py -- Gaussian Elimination & Relevance Scoring Module
=====================================================================
LINEAR ALGEBRA CONCEPT: Solving Systems of Linear Equations (Ax = b)
----------------------------------------------------------------------
Many problems in information retrieval reduce to solving a linear system:

    A x = b

Where:
  - A in R^(m x n) -- coefficient matrix (e.g., term-document relationships)
  - x in R^n       -- unknown vector    (e.g., unknown term weights)
  - b in R^m       -- right-hand side   (e.g., observed relevance scores)

GAUSSIAN ELIMINATION
--------------------
Gaussian elimination solves Ax = b by transforming [A | b] into
row echelon form (upper-triangular) via three elementary row operations:
  1. Swap two rows
  2. Multiply a row by a non-zero scalar
  3. Add a scalar multiple of one row to another
  

Then BACK SUBSTITUTION retrieves x from the upper-triangular system.

CONNECTION TO SEARCH ENGINES
------------------------------
In a real search/recommendation system, we might know:
  - A[i,j] = "how much document j contributes to topic i"
  - b[i]   = "target relevance score for topic i"
  - Solve for x = "the unknown document weights"

This module demonstrates the complete algorithm with a small example
drawn from the vocabulary of the search corpus.
"""

import numpy as np
from typing import Optional

SEP  = "-" * 60
SEP2 = "=" * 60


# =============================================================================
#  CORE GAUSSIAN ELIMINATION
# =============================================================================

def gaussian_elimination(A: np.ndarray, b: np.ndarray,
                          verbose: bool = False) -> Optional[np.ndarray]:
    """
    Solve the linear system Ax = b using Gaussian Elimination with
    partial pivoting followed by back substitution.

    Algorithm
    ---------
    Phase 1 -- Forward Elimination (creates upper-triangular form):
        For each pivot column k:
          a) Partial Pivot: find row with largest |A[i,k]| (numerical stability)
          b) Row Swap:      move that row to position k
          c) Elimination:   for each row i > k:
                              factor = A[i,k] / A[k,k]
                              A[i,:]  = A[i,:] - factor * A[k,:]
                              b[i]    = b[i]   - factor * b[k]
        Result: upper-triangular system [U | c]

    Phase 2 -- Back Substitution:
        x[n] = c[n] / U[n,n]
        For i = n-1 down to 0:
            x[i] = (c[i] - sum_{j>i} U[i,j]*x[j]) / U[i,i]

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
        Coefficient matrix (must be square and non-singular).
    b : np.ndarray, shape (n,)
        Right-hand side vector.
    verbose : bool
        If True, print each elimination step for educational display.

    Returns
    -------
    np.ndarray, shape (n,)
        Solution vector x, or None if the system has no unique solution.
    """
    n = len(b)

    # Build augmented matrix [A | b]
    aug = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

    if verbose:
        print(f"\n  Initial augmented matrix [A | b]:")
        _print_matrix(aug)

    # -- Phase 1: Forward Elimination -----------------------------------------
    for k in range(n):

        # Partial Pivoting: find row with largest |value| in column k
        # (at or below the current diagonal row k)
        max_row = k + np.argmax(np.abs(aug[k:, k]))
        if max_row != k:
            aug[[k, max_row]] = aug[[max_row, k]]   # Row swap
            if verbose:
                print(f"\n  Swap row {k} <-> row {max_row}:")
                _print_matrix(aug)

        # Check for singular matrix (pivot ~= 0)
        if abs(aug[k, k]) < 1e-12:
            print(f"  [WARNING] Near-zero pivot at column {k} -- "
                  f"matrix may be singular.")
            return None

        # Eliminate entries below the pivot
        for i in range(k + 1, n):
            if abs(aug[i, k]) < 1e-12:
                continue   # Already zero, skip

            # Elimination factor: m = A[i,k] / A[k,k]
            factor = aug[i, k] / aug[k, k]

            # Row operation: R_i <- R_i - factor * R_k
            aug[i, :] = aug[i, :] - factor * aug[k, :]

            if verbose:
                print(f"\n  Eliminate row {i}: R{i} <- R{i} - "
                      f"{factor:.4f} * R{k}")
                _print_matrix(aug)

    if verbose:
        print(f"\n  Upper-triangular form [U | c]:")
        _print_matrix(aug)

    # -- Phase 2: Back Substitution -------------------------------------------
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        # x[i] = (c[i] - sum of already-known x values) / U[i,i]
        x[i] = (aug[i, -1] - np.dot(aug[i, i+1:n], x[i+1:n])) / aug[i, i]

    if verbose:
        print(f"\n  Back substitution complete.")

    return x


def _print_matrix(M: np.ndarray):
    """Pretty-print a matrix with aligned columns."""
    for row in M:
        formatted = "  [ " + "  ".join(f"{v:8.4f}" for v in row) + " ]"
        print(formatted)


# =============================================================================
#  DEMO: TERM WEIGHT INFERENCE VIA LINEAR SYSTEM
# =============================================================================

def demo_term_weight_inference(verbose: bool = True) -> dict:
    """
    Demonstrate solving Ax = b in the context of term weight inference.

    SCENARIO
    --------
    Suppose we have 3 "topic experts" who each assess document relevance
    as a weighted sum of 3 key terms. We observe:

        Expert 1: 1.0*x_ml + 0.5*x_svd + 0.3*x_cosine = 0.85
        Expert 2: 0.2*x_ml + 1.0*x_svd + 0.4*x_cosine = 0.72
        Expert 3: 0.1*x_ml + 0.3*x_svd + 1.0*x_cosine = 0.50

    In matrix form:   A * x = b
    Solve for x = [w_ml, w_svd, w_cosine] -- the "true" term weights.

    Returns
    -------
    dict with keys: A, b, terms, solution, residual_norm
    """
    terms = ['machine_learning', 'svd', 'cosine_similarity']

    # Coefficient matrix A: each row = one expert's weight combination
    A = np.array([
        [1.0, 0.5, 0.3],
        [0.2, 1.0, 0.4],
        [0.1, 0.3, 1.0],
    ])

    # Observed relevance scores (right-hand side b)
    b = np.array([0.85, 0.72, 0.50])

    if verbose:
        print(f"\n{SEP2}")
        print(f"  LINEAR SYSTEM DEMO -- TERM WEIGHT INFERENCE")
        print(SEP2)
        print(f"\n  We model relevance scoring as: A * x = b")
        print(f"\n  Terms (unknowns x): {terms}")
        print(f"\n  Coefficient matrix A (expert weight combinations):")
        print(f"  [ml,   svd,  cos]")
        for row in A:
            print(f"  {row}")
        print(f"\n  Observed scores b: {b}")
        print(f"\n  Running Gaussian Elimination...")

    solution = gaussian_elimination(A, b, verbose=verbose)

    if solution is not None and verbose:
        print(f"\n{SEP}")
        print(f"  SOLUTION x = A^(-1) * b:")
        for term, weight in zip(terms, solution):
            print(f"    {term:<22} -> weight = {weight:.6f}")

        residual = np.linalg.norm(A @ solution - b)
        status = "EXACT" if residual < 1e-10 else "Close"
        print(f"\n  Verification -- ||Ax - b||_2 = {residual:.2e}  ({status})")
        print(SEP2)

    residual_norm = float(np.linalg.norm(A @ solution - b)) \
        if solution is not None else None

    return {
        'A': A,
        'b': b,
        'terms': terms,
        'solution': solution,
        'residual_norm': residual_norm
    }


def demo_document_ranking_system(tfidf_matrix_dense: np.ndarray,
                                  docs: list,
                                  verbose: bool = True) -> dict:
    """
    Derive term importance weights by solving a linear system built
    directly from the TF-IDF corpus matrix.

    IDEA
    ----
    Pick a subset of n x n from the TF-IDF matrix and treat it as Ax = b:
      - A    = sub-matrix of TF-IDF weights
      - b    = target importance (e.g., uniform target scores)
      - x    = latent term weights

    This shows Gaussian elimination operating directly on corpus data.

    Parameters
    ----------
    tfidf_matrix_dense : np.ndarray, shape (n_docs, vocab_size)
    docs : list[str]
    verbose : bool

    Returns
    -------
    dict with keys: A, b, solution
    """
    n = min(3, tfidf_matrix_dense.shape[0], tfidf_matrix_dense.shape[1])

    # Use top-n documents and top-n vocabulary terms (by column sum)
    col_sums = tfidf_matrix_dense.sum(axis=0)
    top_term_idx = np.argsort(col_sums)[::-1][:n]

    # Extract sub-matrix and add small diagonal perturbation for invertibility
    A_sub = tfidf_matrix_dense[:n, top_term_idx] + np.eye(n) * 0.01

    # Assign target scores: uniform target
    b_sub = np.ones(n) / n

    if verbose:
        print(f"\n{SEP2}")
        print(f"  CORPUS-DERIVED LINEAR SYSTEM  (A_sub * x = b_sub)")
        print(SEP2)
        print(f"  (Using top-{n} docs x top-{n} TF-IDF terms)\n")
        print(f"  A (TF-IDF sub-matrix + 0.01*I):")
        for row in A_sub:
            print(f"    {row.round(4)}")
        print(f"\n  b (target scores): {b_sub.round(4)}")

    solution = gaussian_elimination(A_sub, b_sub, verbose=False)

    if solution is not None and verbose:
        print(f"\n  Solution x (latent term weights): {solution.round(6)}")
        residual = np.linalg.norm(A_sub @ solution - b_sub)
        status = "EXACT" if residual < 1e-10 else "Close"
        print(f"  ||Ax - b||_2 = {residual:.2e}  ({status})")
        print(SEP2)

    return {'A': A_sub, 'b': b_sub, 'solution': solution}
