# RAG-Based Document Q&A System
### Built with LangChain · FAISS · Groq · RAGAS

An interactive Retrieval-Augmented Generation (RAG) workshop project demonstrating:
- document ingestion
- semantic retrieval
- reranking
- grounded answer generation
- evaluation with RAGAS
- vector database comparison
- structured vs unstructured querying
- real-world RAG limitations

This project is designed for:
- workshops
- classroom demonstrations
- beginner-to-intermediate RAG learning
- experimentation with retrieval systems

---

# What This Project Demonstrates

This repository walks through the complete lifecycle of a modern RAG pipeline:

1. Load and parse PDF + HTML documents
2. Chunk documents into semantic units
3. Generate embeddings using open-source models
4. Store embeddings inside FAISS (scripts) and ChromaDB (notebook)
5. Perform semantic retrieval
6. Improve retrieval using reranking
7. Generate grounded answers using Groq-hosted LLMs
8. Evaluate system quality using RAGAS
9. Demonstrate where RAG works well and where it fails

---

# System Architecture

```text
Documents (PDF + HTML)
            |
            v
Document Loaders
(PyPDFLoader for PDF, requests + BeautifulSoup for HTML)
            |
            v
Chunking
(RecursiveCharacterTextSplitter: chunk_size=700, chunk_overlap=150)
            |
            v
Embedding Model (BGE: BAAI/bge-base-en-v1.5)
            |
            v
Vector Store
(FAISS — lab scripts / ChromaDB — notebook)
            |
            v
Semantic Retrieval
(top-k candidates)
            |
            v
Cross-Encoder Reranking
(cross-encoder/ms-marco-MiniLM-L-6-v2)
            |
            v
LLM (Groq — llama-3.3-70b-versatile)
            |
            v
Grounded Answer Generation
            |
            v
RAGAS Evaluation
```

---

# Project Structure

```text
lab1_rag/
|
+-- data/
|   +-- pdfs/
|   |   +-- ipl_2025_wikipedia.pdf
|   |
|   +-- financial_data.xlsx
|   +-- complex_financial_dataset.xlsx
|
+-- vector_store/
|   +-- FAISS index files
|
+-- chroma_store/
|   +-- ChromaDB persistence files (notebook only)
|
+-- notebooks/
|   +-- RAG_Workshop_Interactive.ipynb
|
+-- lab1_01_ingest.py
+-- lab1_02_retrieval.py
+-- lab1_03_rag_chain.py
+-- lab1_04_evaluate.py
|
+-- test_questions.json
+-- eval_results.csv
+-- corpus_summary.json
|
+-- requirements.txt
+-- .env
+-- README.md
```

---

# Technologies Used

| Technology | Purpose |
|---|---|
| LangChain | RAG orchestration |
| FAISS | Semantic vector retrieval (lab scripts) |
| ChromaDB | Persistent vector database (notebook) |
| HuggingFace Embeddings (BGE) | Open-source embeddings (`BAAI/bge-base-en-v1.5`) |
| CrossEncoder | Retrieval reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| Groq | Fast LLM inference (`llama-3.3-70b-versatile`) |
| RAGAS | RAG evaluation metrics |
| Pandas | Structured querying and analytics |
| Python 3.11 | Core implementation |

---

# Data Sources

## PDF

- `data/pdfs/ipl_2025_wikipedia.pdf` — IPL 2025 Wikipedia article

## HTML (fetched live during ingestion)

| Source Key | URL |
|---|---|
| `ipl_general` | https://en.wikipedia.org/wiki/Indian_Premier_League |
| `rcb_team` | https://en.wikipedia.org/wiki/Royal_Challengers_Bangalore |
| `ipl_2025_suspension` | https://en.wikipedia.org/wiki/2025_Indian_Premier_League#Suspension |

> Note: The IPL 2025 tournament article URL is present in the code but commented out. Only the three sources above are active.

## Excel (notebook only)

- `data/financial_data.xlsx`
- `data/complex_financial_dataset.xlsx`

Excel files are used exclusively inside the Jupyter notebook to demonstrate RAG aggregation failures compared to exact Pandas computation. They are **not** ingested by the lab scripts.

---

# APIs Required

## Groq API Key (Free)

Used for:
- grounded answer generation (lab scripts + notebook)
- RAGAS evaluation
- semantic reasoning

Get API key:
https://console.groq.com/keys

---

# Environment Setup

## Step 1 — Create Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
```

---

## Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 3 — Configure Environment Variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
```

---

# Running the Labs

## Step 1 — Document Ingestion

```bash
python lab1_01_ingest.py
```

Outputs:
- `vector_store/` — FAISS index
- `corpus_summary.json` — document and chunk counts

## Step 2 — Semantic Retrieval

```bash
python lab1_02_retrieval.py
```

Must be run after Step 1.

## Step 3 — RAG Pipeline

```bash
python lab1_03_rag_chain.py
```

Must be run after Steps 1 and 2. Launches an interactive question mode after running demo queries.

## Step 4 — RAG Evaluation

```bash
python lab1_04_evaluate.py
```

Must be run after Steps 1–3. Outputs:
- `eval_results.csv` — per-question RAGAS scores

---

# Interactive Jupyter Notebook

The notebook contains:
- guided exercises
- TODO sections
- retrieval experiments
- reranking demonstrations
- RAG failure examples
- FAISS vs ChromaDB comparison
- structured vs semantic querying (Pandas vs RAG on Excel data)

Notebook:

```text
notebooks/RAG_Workshop_Interactive.ipynb
```

---

# Key Concepts Demonstrated

| Concept | How It Is Demonstrated |
|---|---|
| Semantic Search | FAISS vector retrieval (k=6) |
| Chunking | RecursiveCharacterTextSplitter (chunk_size=700, chunk_overlap=150) |
| Embeddings | BGE model — `BAAI/bge-base-en-v1.5` |
| Reranking | CrossEncoder — `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Grounded Generation | Groq-hosted LLM — `llama-3.3-70b-versatile` |
| Vector Databases | FAISS (lab scripts) vs ChromaDB (notebook) |
| Evaluation | RAGAS metrics |
| Metadata Filtering | source / type / page metadata |

---

# RAG Prompt Template

The following system prompt is used in `lab1_03_rag_chain.py` to enforce grounded generation:

```text
You are an expert assistant for IPL 2025 cricket questions.

Answer ONLY using the context below.

Rules:
1. Do NOT use outside knowledge
2. If the answer is not present, say:
   "I don't know based on the provided documents"
3. Always cite sources using [Source X]
4. Keep answers concise and factual

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
```

---

# Where RAG Works Well

RAG performs strongly for:
- PDFs
- articles
- documentation
- semantic Q&A
- contextual information retrieval
- grounded natural-language responses

---

# Where RAG Struggles

| Problem Type | Why |
|---|---|
| Aggregation | Requires exhaustive retrieval |
| Exact analytics | Semantic retrieval is approximate |
| Structured filtering | Better suited for SQL/Pandas |
| Real-time information | Static corpus becomes stale |
| Deterministic computation | Retrieval may omit rows |


---

# FAISS vs ChromaDB

| Feature | FAISS | ChromaDB |
|---|---|---|
| Lightweight | ✅ | ⚠️ |
| Persistent Storage | Limited | ✅ |
| Beginner Friendly | ✅ | ✅ |
| Local Retrieval Speed | Very Fast | Fast |
| Metadata Support | Basic | Better |
| Used In | Lab scripts | Notebook only |

> ChromaDB is demonstrated exclusively in the Jupyter notebook.
> All four lab scripts (`lab1_01` through `lab1_04`) use FAISS only.

---

# Groq Model Used

| Model | Used In |
|---|---|
| `llama-3.3-70b-versatile` | All lab scripts and RAGAS evaluation |

> The lab scripts use `llama-3.3-70b-versatile` for both RAG answer generation and RAGAS evaluation.
> If you hit Groq rate limits, you can switch to `llama-3.1-8b-instant` in `lab1_03_rag_chain.py` and `lab1_04_evaluate.py`.

---

# RAGAS Metrics Explained

| Metric | Meaning | Target |
|---|---|---|
| Faithfulness | Is answer grounded in retrieved context? | ≥ 0.85 |
| Answer Relevancy | Does answer address the question? | ≥ 0.80 |
| Context Recall | Was necessary information retrieved? | ≥ 0.75 |
| Context Precision | Was retrieved context useful? | ≥ 0.70 |

---

# Common Issues and Fixes

## Missing `openpyxl`

```bash
pip install openpyxl
```

## Missing `chromadb`

```bash
pip install chromadb
```

Required for the notebook. Not needed for the four lab scripts.

## Missing `ipywidgets`

```bash
pip install ipywidgets
```

## Groq Rate Limits

Switch to the smaller model in `lab1_03_rag_chain.py` and `lab1_04_evaluate.py`:

```python
model="llama-3.1-8b-instant"
```

## Vector store not found

Run `lab1_01_ingest.py` before any other script. The FAISS index must exist at `vector_store/` before retrieval or generation can proceed.

---

# Student Exercises

## Beginner
- modify chunk size (`chunk_size` in `lab1_01_ingest.py`)
- modify k value (`k=6` in `lab1_02_retrieval.py` and `lab1_03_rag_chain.py`)
- ask custom questions in interactive mode

## Intermediate
- remove the CrossEncoder reranking step and compare retrieval quality
- compare FAISS vs ChromaDB in the notebook

## Advanced
- identify RAG failure cases using the financial Excel dataset
- improve retrieval quality by adjusting the refinement scoring
- experiment with different embedding models

---

# Important Takeaway

```text
RAG is one tool — not the solution to every problem.
```

Use:
- RAG for semantic retrieval over unstructured text (PDFs, HTML)
- SQL/Pandas for analytics over structured data (Excel, databases)
- APIs/tools for real-time information

Choosing the correct architecture matters more than using the most advanced model.

---

# License

This repository is intended for:
- educational use
- workshops
- experimentation
- learning purposes

Not intended for production deployments.
