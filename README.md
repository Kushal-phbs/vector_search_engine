# 🔍 Vector Space Search Engine (Mini Google)

A simple **search engine implementation in Python** using the **Vector Space Model (VSM)**.
This project demonstrates how search engines rank documents based on **TF-IDF and cosine similarity**.

---

## 📌 Features

* Text preprocessing (lowercasing, cleaning, stopword removal)
* TF-IDF vectorization
* Cosine similarity-based ranking
* Command-line interface (CLI)
* Handles:

  * No-result queries
  * Exit commands
  * Help instructions

---

## 🧠 How It Works

1. **Input documents** are preprocessed
2. Text is converted into vectors using **TF-IDF**
3. User query is processed the same way
4. **Cosine similarity** compares query with documents
5. Documents are ranked by relevance

---

## 📂 Project Structure

vector_search_engine/
│── data/
│   └── documents.txt
│── main.py
│── preprocess.py
│── vectorize.py
│── search.py
│── README.md

---

## ⚙️ Installation

### 1. Install required libraries

pip install scikit-learn nltk

---

### 2. Download NLTK data (run once)

import nltk
nltk.download('stopwords')

---

## ▶️ How to Run

python main.py

---

## 💻 Usage Instructions

* Enter a search query and press Enter
* Type `help` → to see instructions
* Type `exit` → to quit the program

---

## 🧪 Example

**Input:**
jackfruit

**Output:**
Top Results:

1. Jackfruit can be used in vegan cooking
2. Jackfruit is a tropical fruit rich in nutrients

---

## 📊 Core Formula

cos(θ) = (A · B) / (||A|| ||B||)

* Value closer to **1 → more relevant**
* Value closer to **0 → less relevant**

---

## 🚀 Improvements (Future Scope)

* Add web interface using Flask
* Use advanced embeddings (Sentence Transformers)
* Add spell correction / suggestions
* Use large datasets (Wikipedia, news articles)

---

## 🎓 Learning Outcomes

* Understanding of Vector Space Model
* TF-IDF weighting
* Cosine similarity
* Basic Information Retrieval system design

---

## 👨‍💻 Author

* Your Name

---

## 📄 License

This project is for educational purposes.
