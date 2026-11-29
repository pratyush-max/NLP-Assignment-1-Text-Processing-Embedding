<div align="center">

<img src="assets/readme-banner.svg" alt="NLP Assignment 1 Banner — Text Processing and Word Embeddings" width="100%" />

# NLP Assignment 1: Text Processing & Word Embeddings

**A beginner-friendly practical implementation of text preprocessing, tokenization, Bag of Words, TF-IDF, and Word2Vec embeddings in Python.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![NLTK](https://img.shields.io/badge/NLP-NLTK-0284C7?style=for-the-badge)](https://www.nltk.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-BoW%20%26%20TF--IDF-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Gensim](https://img.shields.io/badge/Gensim-Word2Vec-0E7490?style=for-the-badge)](https://radimrehurek.com/gensim/)

*Assignment 01 — Companion to [NLP Assignment 02: Data Augmentation & LSTM Classification](https://github.com/pratyush-max/NLP-Assignment-2-Data-Augmentation-LSTM)*

</div>

---

## Table of Contents

- [1. About the Assignment](#1-about-the-assignment)
- [2. Objectives](#2-objectives)
- [3. Concepts Covered](#3-concepts-covered)
- [4. Project Workflow](#4-project-workflow)
- [5. Implementation Details](#5-implementation-details)
- [6. Results and Observations](#6-results-and-observations)
- [7. Technologies Used](#7-technologies-used)
- [8. Project Structure](#8-project-structure)
- [9. Installation Instructions](#9-installation-instructions)
- [10. How to Run the Notebook](#10-how-to-run-the-notebook)
- [11. Learning Outcomes](#11-learning-outcomes)
- [12. Conclusion](#12-conclusion)

---

## 1. About the Assignment

Machine learning algorithms operate on numerical values rather than raw text. Before building any Natural Language Processing (NLP) model, raw human language must be cleaned, split into meaningful units, and transformed into numerical vectors.

This project demonstrates the complete foundational NLP pipeline in [`NLP_Assignment_1.ipynb`](NLP_Assignment_1.ipynb) using a small, easy-to-follow dataset of 10 sample sentences about Python programming and NLP. Keeping the corpus compact makes it straightforward to inspect every intermediate output—from cleaned tokens and document-term tables to learned Word2Vec vectors.

---

## 2. Objectives

- Understand why text preprocessing and numerical representation are required in NLP.
- Perform sentence tokenization and word tokenization using `NLTK`.
- Clean raw sentences step by step using lowercasing, punctuation removal, whitespace normalization, stopword filtering, stemming, and lemmatization.
- Convert cleaned sentences into sparse document vectors using **Bag of Words (BoW)** and **TF-IDF**.
- Train dense word vectors using **Word2Vec**, inspect numerical embeddings, compute cosine similarity between words, and visualize embeddings in 2D space.

---

## 3. Concepts Covered

| Stage | Technique | Purpose |
| :--- | :--- | :--- |
| **Tokenization** | Sentence & Word Tokenization | Splits paragraphs into sentences (`sent_tokenize`) and sentences into individual word tokens (`word_tokenize`). |
| **Normalization** | Lowercasing, Punctuation & Space Removal | Treats capitalized variants identically (`"Python"` vs. `"python"`) and removes noisy symbols and extra whitespace. |
| **Filtering** | Stopword Removal | Removes frequent function words (`"is"`, `"a"`, `"for"`, `"and"`) that carry minimal topic information. |
| **Root Reduction** | Stemming vs. Lemmatization | Compares rule-based suffix stripping (`PorterStemmer`) against dictionary-based base words (`WordNetLemmatizer`). |
| **Sparse Representation** | Bag of Words & TF-IDF | Represents each sentence by word counts (`CountVectorizer`) or importance-weighted scores (`TfidfVectorizer`). |
| **Dense Embeddings** | Word2Vec & Cosine Similarity | Learns compact continuous vectors (`vector_size=10`) from surrounding word context and measures word similarity. |

---

## 4. Project Workflow

```mermaid
flowchart TD
    A["1. Raw Sample Text (10 Sentences)"] --> B["2. Text Cleaning (Lowercase, Punctuation, Extra Spaces)"]
    B --> C["3. Tokenization (Sentence & Word Tokens)"]
    C --> D["4. Stopword Removal & WordNet Lemmatization"]
    D --> E["5. Numerical Text Representation"]
    E --> F["Bag of Words — CountVectorizer (10 x 52)"]
    E --> G["TF-IDF — TfidfVectorizer (10 x 52)"]
    E --> H["Word2Vec Embeddings — Gensim (52 x 10)"]
    H --> I["6. Cosine Similarity & 2D PCA Plot"]
```

---

## 5. Implementation Details

1. **Sample Text Dataset:** A curated list of 10 sentences containing mixed capitalization, punctuation (`!`, `.`, `,`), and extra spaces so each cleaning operation produces a clear, visible change.
2. **Sentence and Word Tokenization:** Combines the first three sentences into a paragraph to demonstrate `sent_tokenize`, followed by `word_tokenize` on an individual sentence.
3. **Step-by-Step Preprocessing Comparison:** Walks through lowercasing, `string.punctuation` removal, regular-expression space cleanup, English stopword removal, and a direct comparison of `PorterStemmer` vs. `WordNetLemmatizer`. Because lemmatization preserves valid dictionary words, `preprocess_text()` applies lemmatization across all 10 sentences.
4. **Bag of Words (`CountVectorizer`) & TF-IDF (`TfidfVectorizer`):** Builds document-term matrices across the 52 unique cleaned vocabulary words and displays slices as readable `pandas` DataFrames.
5. **Word2Vec (`gensim.models.Word2Vec`):** Trains a reproducible 10-dimensional Word2Vec model (`window=4`, `min_count=1`, `epochs=150`, `seed=42`, `workers=1`), displays full vectors for selected words, computes pairwise cosine similarities, and projects the top 15 words to 2D using `PCA`.

---

## 6. Results and Observations

All outputs and figures below come directly from executing [`NLP_Assignment_1.ipynb`](NLP_Assignment_1.ipynb).

### 6.1 Preprocessing & Tokenization Walkthrough

| Step | Output |
| :--- | :--- |
| **Original Sentence** | `'   Natural Language Processing helps computers   understand human languages!  '` |
| **1. Lowercased** | `'   natural language processing helps computers   understand human languages!  '` |
| **2. Punctuation Removed** | `'   natural language processing helps computers   understand human languages  '` |
| **3. Extra Spaces Removed** | `'natural language processing helps computers understand human languages'` |
| **4. Stopwords Removed** | `['natural', 'language', 'processing', 'helps', 'computers', 'understand', 'human', 'languages']` |
| **5a. Stemmed (`PorterStemmer`)** | `['natur', 'languag', 'process', 'help', 'comput', 'understand', 'human', 'languag']` |
| **5b. Lemmatized (`WordNetLemmatizer`)** | `['natural', 'language', 'processing', 'help', 'computer', 'understand', 'human', 'language']` |

### 6.2 Comparison of Representation Methods

| Method | Output Level | Matrix / Vector Shape | Representation Type | Captures Word Similarity? |
| :--- | :--- | :--- | :--- | :--- |
| **Bag of Words (BoW)** | Sentence / Document | `(10, 52)` | Sparse integer word counts | No |
| **TF-IDF** | Sentence / Document | `(10, 52)` | Sparse weighted decimals (`0.000`–`1.000`) | No |
| **Word2Vec** | Individual Word | `(52, 10)` | Dense continuous floats | Yes (context-based) |

- **Sample TF-IDF Weights (First 5 Sentences, Selected Terms):** Words specific to a single sentence receive higher weights (for example, `computer = 0.341` in Sentence 1; `building = 0.377` and `clean = 0.377` in Sentence 3; `called = 0.394` in Sentence 4).

### 6.3 Word2Vec Embeddings & Cosine Similarity

Sample 10-dimensional embedding learned for `"python"`:

```text
Vector for 'python':
[ 0.0766 -0.0489 -0.0254  0.0098  0.0375 -0.0953 -0.012  -0.0913  0.0327  0.0242]
```

| Word Pair | Verified Cosine Similarity | Interpretation |
| :--- | :---: | :--- |
| `("python", "student")` | `0.7027` | Co-occur in sentences describing students writing Python code and using libraries. |
| `("machine", "learning")` | `0.4878` | Frequently appear side by side as a phrase across multiple sentences. |
| `("word", "text")` | `0.3886` | Share neighboring vocabulary related to embeddings and preprocessing. |
| `("nlp", "model")` | `-0.1501` | Limited direct context overlap in a small 10-sentence sample corpus. |

<p align="center">
  <img src="assets/word2vec-pca.png" alt="2D PCA Projection of Word2Vec Word Embeddings" width="78%" />
  <br />
  <em>2D PCA projection of the top 15 vocabulary word embeddings trained in Assignment 1.</em>
</p>

### Key Observations
1. **Lemmatization vs. Stemming:** `PorterStemmer` produced truncated stems (`"languag"`, `"comput"`), while `WordNetLemmatizer` preserved readable dictionary words (`"language"`, `"computer"`) and merged singular/plural forms cleanly.
2. **BoW vs. TF-IDF:** Both methods generated `(10, 52)` sparse document-term tables, but TF-IDF reduced the influence of words repeated across many sentences and highlighted distinctive terms.
3. **Word2Vec Context Learning:** Representing each word as a 10-number dense vector enabled cosine similarity queries between individual words, demonstrating how contextual embeddings work—while also showing why real-world Word2Vec models benefit from much larger text corpora.

---

## 7. Technologies Used

- **Language:** Python 3.12
- **Environment:** Jupyter Notebook (`jupyter`, `ipykernel`)
- **NLP Preprocessing & Tokenization:** `nltk` (`punkt`, `stopwords`, `wordnet`), Python `re` and `string`
- **Feature Extraction & Dimensionality Reduction:** `scikit-learn` (`CountVectorizer`, `TfidfVectorizer`, `PCA`)
- **Word Embeddings:** `gensim` (`Word2Vec`)
- **Data Handling & Plotting:** `pandas`, `numpy`, `matplotlib`

---

## 8. Project Structure

```text
NLP-Assignment-1-Text-Processing-Embedding/
├── NLP_Assignment_1.ipynb      # Main Jupyter Notebook with code, explanations, and outputs
├── README.md                   # Project documentation
├── requirements.txt            # Required Python packages
├── .gitignore                  # Git ignore rules for virtual environments and caches
└── assets/
    ├── readme-banner.svg       # Custom SVG header banner
    └── word2vec-pca.png        # Exported 2D PCA Word2Vec scatter plot from execution
```

---

## 9. Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/pratyush-max/NLP-Assignment-1-Text-Processing-Embedding.git
   cd NLP-Assignment-1-Text-Processing-Embedding
   ```

2. **Create and activate a Python 3.12 virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     py -3.12 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 10. How to Run the Notebook

1. Launch Jupyter Notebook from the activated virtual environment:
   ```bash
   jupyter notebook
   ```
2. Open **`NLP_Assignment_1.ipynb`** in your browser.
3. Select **Kernel -> Restart & Run All** to execute every cell sequentially from start to finish. Required `NLTK` corpora (`punkt`, `punkt_tab`, `stopwords`, `wordnet`) download automatically in the imports cell.

---

## 11. Learning Outcomes

- Practical understanding of how raw text is normalized and tokenized before modeling.
- Ability to explain the difference between **stemming** and **lemmatization** with concrete examples.
- Clear grasp of **sparse document representations** (Bag of Words, TF-IDF) versus **dense word embeddings** (Word2Vec).
- Hands-on experience inspecting embedding vectors, calculating cosine similarity, and projecting vectors into 2D with PCA.

---

## 12. Conclusion

This assignment builds a clear, step-by-step foundation for Natural Language Processing in Python. By transforming noisy sample sentences into clean tokens, sparse document matrices (BoW and TF-IDF), and dense contextual vectors (Word2Vec), it demonstrates the essential text representation techniques used across modern NLP pipelines.

---

<div align="center">

**Prepared by [Pratyush (@pratyush-max)](https://github.com/pratyush-max)**  
[Repository Link](https://github.com/pratyush-max/NLP-Assignment-1-Text-Processing-Embedding) • [Next: NLP Assignment 02 (Data Augmentation & LSTM)](https://github.com/pratyush-max/NLP-Assignment-2-Data-Augmentation-LSTM)

</div>
