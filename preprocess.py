"""
preprocess.py — Text Preprocessing Module
==========================================
LINEAR ALGEBRA CONCEPT: Basis Preparation
------------------------------------------
Before we can represent documents as vectors in a vector space, we must
agree on a common vocabulary (the "basis" of our vector space).

Preprocessing ensures every document uses the same canonical token set:
  - Lowercasing        → case-insensitive basis
  - Regex cleaning     → removes non-alphabetic noise
  - Stopword removal   → eliminates low-information dimensions

The result is a list of meaningful tokens that will become the axes
(dimensions) of the TF-IDF vector space.
"""

import re
from nltk.corpus import stopwords

# --------------------------------------------------------------------------
# Build the set of stopwords — these terms add almost no discriminating
# signal and would bloat the dimensionality of our vector space needlessly.
# --------------------------------------------------------------------------
stop_words = set(stopwords.words('english'))


def preprocess(text: str) -> list[str]:
    """
    Clean and tokenize a raw text string.

    Steps
    -----
    1. Lowercase  → collapse case variants into one dimension
    2. Regex sub  → keep only [a-z] and whitespace (pure alphabetic basis)
    3. Split      → tokenize into individual terms
    4. Filter     → drop stopwords (reduce irrelevant dimensions)

    Parameters
    ----------
    text : str
        Raw document or query string.

    Returns
    -------
    list[str]
        Ordered list of cleaned, meaningful tokens.
    """
    # Step 1 — Lowercase: ensures "Matrix" and "matrix" map to the same dimension
    text = text.lower()

    # Step 2 — Remove non-alphabetic characters (punctuation, digits, symbols)
    text = re.sub(r'[^a-z\s]', '', text)

    # Step 3 — Split on whitespace to get individual tokens
    tokens = text.split()

    # Step 4 — Remove stopwords: keep only semantically significant terms
    tokens = [word for word in tokens if word not in stop_words]

    return tokens