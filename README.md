# 🔍 Enhanced Vector Space Search Engine (Linear Algebra Edition)

A comprehensive **search engine and linear algebra demonstration** implemented in Python. This project moves beyond simple keyword matching by incorporating **Singular Value Decomposition (SVD)** for semantic search and **Gaussian Elimination** for relevance scoring.

---

## 📌 Project Overview

This engine treats documents and queries as vectors in a high-dimensional space. It demonstrates core Information Retrieval (IR) concepts through the lens of pure linear algebra:
*   **Vector Space Model (VSM):** Documents as vectors in $\mathbb{R}^{|V|}$.
*   **Linear Transformations:** TF-IDF as a mapping from term-frequency space to weighted space.
*   **Dimensionality Reduction:** Using SVD/LSA to capture latent semantic concepts.
*   **Linear Systems:** Solving $Ax = b$ to infer term weights or document relevance.

---

## 🚀 Key Features

*   **Interactive CLI:** A multi-mode interface to explore different search and math concepts.
*   **LSA Search (SVD):** Finds semantically related documents even when keywords don't match (Latent Semantic Analysis).
*   **Gaussian Elimination Solver:** A custom implementation of $Ax=b$ to solve hand-crafted or corpus-derived linear systems.
*   **Custom Linear Transforms:** Modify the search space by applying amplification matrices ($W$) to emphasize key terms.
*   **Comparison Mode:** Side-by-side evaluation of TF-IDF (keyword) vs. SVD (concept) rankings.

---

## 📂 Project Structure

```text
vector_search_engine/
│── data/
│   └── documents.txt       # The document corpus (ID|Text)
│── main.py                 # Interactive entry point & coordinator
│── preprocess.py           # Text cleaning & basis preparation
│── vectorize.py            # TF-IDF transformations & weight matrices
│── search.py               # Cosine similarity & ranking logic
│── svd_module.py           # SVD / Latent Semantic Analysis logic
│── linear_systems.py       # Gaussian elimination & Ax=b demos
│── .gitignore              # Project exclusions
└── README.md               # You are here
```

---

## ⚙️ Setup & Installation

### 1. Install dependencies
```powershell
pip install scikit-learn nltk numpy
```

### 2. Download NLTK data
The project requires the `stopwords` dataset for preprocessing:
```powershell
python -c "import nltk; nltk.download('stopwords')"
```

---

## ▶️ Execution

Launch the interactive search engine:
```powershell
python main.py
```

### Available Modes:
1.  **Standard Search:** Basic TF-IDF cosine similarity.
2.  **SVD / LSA Search:** Concept-based search using dimensionality reduction.
3.  **Compare Results:** Side-by-side TF-IDF vs. SVD comparison.
4.  **Linear Systems Demo:** Step-by-step Gaussian Elimination visualization.
5.  **Linear Transform:** Custom matrix multiplication to scale the vector space.

---

## 📊 Mathematical Concepts Demonstrated

### 1. Cosine Similarity (Inner Product)
$cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|}$
Measures the angle between the query vector and document vectors.

### 2. Latent Semantic Analysis (SVD)
$M \approx U \Sigma V^T$
Reduces noise and captures synonyms by projecting documents into a lower-dimensional $k$-concept space.

### 3. Gaussian Elimination
Solving $Ax = b$ via forward elimination and back substitution to find unknown importance weights $x$.

---

## 🎓 Learning Outcomes

*   Understanding how text is maped to a mathematical basis.
*   Implementing matrix operations for information retrieval.
*   Grasping the power of SVD in handling linguistic ambiguity.
*   Visualizing the step-by-step process of solving linear systems.

---

## 📄 License
This project is for educational purposes.
