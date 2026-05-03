# ─────────────────────────────────────────────────────────────────────────────
# lab1_01_ingest.py
# Step 1: Load → Parse → Chunk → Embed → Index
#
# What this file does:
#   1. Reads ipl_2025_wikipedia.pdf using PyMuPDF
#   2. Fetches 4 IPL Wikipedia HTML pages using requests + BeautifulSoup
#   3. Splits all text into chunks using RecursiveCharacterTextSplitter
#   4. Generates embeddings using all-MiniLM-L6-v2 (free, runs locally)
#   5. Saves a FAISS index to vector_store/ for use in later steps
# ─────────────────────────────────────────────────────────────────────────────

import os
import json
import fitz                                         # PyMuPDF — reads PDFs
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
PDF_DIR         = os.path.join(BASE_DIR, "data", "pdfs")
HTML_DIR        = os.path.join(BASE_DIR, "data", "html")
VECTOR_STORE    = os.path.join(BASE_DIR, "vector_store")

os.makedirs(HTML_DIR,     exist_ok=True)
os.makedirs(VECTOR_STORE, exist_ok=True)

# ── HTML sources to fetch ─────────────────────────────────────────────────────
HTML_SOURCES = [
    {
        "url":      "https://en.wikipedia.org/wiki/2025_Indian_Premier_League",
        "name":     "ipl_2025_tournament",
        "topic":    "IPL 2025 tournament results, winner, suspension, stats"
    },
    {
        "url":      "https://en.wikipedia.org/wiki/Indian_Premier_League",
        "name":     "ipl_general",
        "topic":    "IPL general format, rules, history, teams"
    },
    {
        "url":      "https://en.wikipedia.org/wiki/Royal_Challengers_Bengaluru",
        "name":     "rcb_team",
        "topic":    "Royal Challengers Bengaluru team page - IPL 2025 winners"
    },
    {
        "url":      "https://en.wikipedia.org/wiki/2025_Indian_Premier_League",  
        "name":     "ipl_2025_suspension",
        "topic":    "IPL 2025 suspension due to India-Pakistan conflict"
    },
]

# ═════════════════════════════════════════════════════════════════════════════
# STEP 1A — Parse PDF
# ═════════════════════════════════════════════════════════════════════════════

def parse_pdf(pdf_path: str) -> list[Document]:
    """
    Reads every page of the PDF and returns a list of LangChain Documents.
    Each Document = one page, with metadata (source, page number, type).
    """
    print(f"\n📄 Parsing PDF: {os.path.basename(pdf_path)}")
    docs = []

    pdf = fitz.open(pdf_path)                       # open the PDF file
    for page_num in tqdm(range(len(pdf)), desc="   Pages"):
        page = pdf[page_num]
        text = page.get_text()                      # extract raw text from page

        if not text.strip():                        # skip empty/image-only pages
            continue

        docs.append(Document(
            page_content=text,
            metadata={
                "source":   os.path.basename(pdf_path),
                "page":     page_num + 1,           # human-readable page number
                "type":     "pdf",
                "topic":    "IPL 2025 Wikipedia export"
            }
        ))

    pdf.close()
    print(f"   ✅ Extracted {len(docs)} pages from PDF")
    return docs


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1B — Fetch and Parse HTML pages
# ═════════════════════════════════════════════════════════════════════════════

def fetch_html(source: dict) -> Document | None:
    """
    Fetches one HTML page, strips navigation/scripts/styles,
    and returns a LangChain Document with metadata.
    """
    url   = source["url"]
    name  = source["name"]
    topic = source["topic"]

    try:
        headers = {"User-Agent": "Mozilla/5.0"}     # avoid bot-blocking
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")

        # Remove noisy elements that don't add knowledge
        for tag in soup(["script", "style", "nav", "footer",
                         "header", "table", "sup", ".references"]):
            tag.decompose()

        # Get main content only (Wikipedia uses <div id="mw-content-text">)
        main = soup.find("div", {"id": "mw-content-text"})
        text = main.get_text(separator="\n") if main else soup.get_text(separator="\n")

        # Clean up excessive whitespace
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        clean_text = "\n".join(lines)

        # Save raw HTML locally for reference
        html_path = os.path.join(HTML_DIR, f"{name}.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(response.text)

        print(f"   ✅ {name} — {len(clean_text):,} characters fetched")

        return Document(
            page_content=clean_text,
            metadata={
                "source":   url,
                "name":     name,
                "type":     "html",
                "topic":    topic
            }
        )

    except Exception as e:
        print(f"   ❌ Failed to fetch {url}: {e}")
        return None


def parse_all_html(sources: list[dict]) -> list[Document]:
    print(f"\n🌐 Fetching {len(sources)} HTML pages...")
    docs = []
    for source in sources:
        doc = fetch_html(source)
        if doc:
            docs.append(doc)
    print(f"   ✅ Successfully fetched {len(docs)}/{len(sources)} HTML pages")
    return docs


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — Chunk documents
# ═════════════════════════════════════════════════════════════════════════════

def chunk_documents(docs: list[Document]) -> list[Document]:
    """
    Splits large documents into smaller overlapping chunks.

    Why these settings?
    - chunk_size=500:    Small enough that each chunk covers one topic/fact.
                        Large enough to have meaningful context.
    - chunk_overlap=100: 20% overlap ensures facts that span chunk boundaries
                        are not lost — both neighbouring chunks contain them.
    - separators:        Tries to split on paragraphs first, then sentences,
                        then words — never mid-word.
    """
    print(f"\n✂️  Chunking {len(docs)} documents...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],   # priority order
        length_function=len,
    )

    chunks = splitter.split_documents(docs)

    # Add chunk index to metadata for traceability
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    print(f"   ✅ Created {len(chunks)} chunks from {len(docs)} documents")
    print(f"   📊 Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")
    return chunks


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — Generate embeddings
# ═════════════════════════════════════════════════════════════════════════════

def load_embedding_model() -> HuggingFaceEmbeddings:
    """
    Loads all-MiniLM-L6-v2 — a lightweight open-source sentence embedding model.

    Why this model?
    - Completely free, runs locally (no API call, no cost)
    - Downloads once (~90MB), cached automatically
    - Fast: ~14,000 sentences/sec on CPU
    - Strong semantic understanding for English text
    - Perfect for RAG retrieval tasks
    """
    print("\n🤖 Loading embedding model (all-MiniLM-L6-v2)...")
    print("   ℹ️  First run will download ~90MB — subsequent runs use cache")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},             # use CPU (works on all machines)
        encode_kwargs={"normalize_embeddings": True} # normalise for cosine similarity
    )

    print("   ✅ Embedding model loaded successfully")
    return embeddings


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — Build and save FAISS index
# ═════════════════════════════════════════════════════════════════════════════

def build_faiss_index(chunks: list[Document],
                      embeddings: HuggingFaceEmbeddings) -> FAISS:
    """
    Embeds all chunks and stores them in a FAISS index.

    FAISS (Facebook AI Similarity Search):
    - Stores all chunk embeddings as vectors in memory
    - At query time: embeds the query → finds nearest vectors (cosine similarity)
    - Returns the most semantically similar chunks to the query
    """
    print(f"\n📦 Building FAISS index for {len(chunks)} chunks...")
    print("   ℹ️  This may take 1-2 minutes on first run...")

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Save index to disk so we don't re-embed every time
    vectorstore.save_local(VECTOR_STORE)
    print(f"   ✅ FAISS index saved to: {VECTOR_STORE}")

    # Save a small corpus summary for reference
    summary = {
        "total_chunks":     len(chunks),
        "sources":          list(set(c.metadata.get("source", "") for c in chunks)),
        "types":            list(set(c.metadata.get("type", "") for c in chunks)),
        "vector_store_path": VECTOR_STORE
    }
    summary_path = os.path.join(BASE_DIR, "corpus_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"   📋 Corpus summary saved to: corpus_summary.json")

    return vectorstore


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  LAB 1 — Step 1: Ingestion Pipeline")
    print("  IPL 2025 · RAG Document Q&A System")
    print("=" * 60)

    # ── 1. Parse PDF ──────────────────────────────────────────────────────────
    pdf_path = os.path.join(PDF_DIR, "ipl_2025_wikipedia.pdf")

    if not os.path.exists(pdf_path):
        print(f"\n❌ PDF not found at: {pdf_path}")
        print("   Please download the Wikipedia IPL 2025 page as PDF")
        print("   and place it in data/pdfs/ipl_2025_wikipedia.pdf")
        return

    pdf_docs  = parse_pdf(pdf_path)

    # ── 2. Fetch HTML pages ───────────────────────────────────────────────────
    html_docs = parse_all_html(HTML_SOURCES)

    # ── 3. Combine all documents ──────────────────────────────────────────────
    all_docs = pdf_docs + html_docs
    print(f"\n📚 Total documents loaded: {len(all_docs)}")
    print(f"   PDF pages : {len(pdf_docs)}")
    print(f"   HTML pages: {len(html_docs)}")

    # ── 4. Chunk ──────────────────────────────────────────────────────────────
    chunks = chunk_documents(all_docs)

    # ── 5. Load embedding model ───────────────────────────────────────────────
    embeddings = load_embedding_model()

    # ── 6. Build and save FAISS index ─────────────────────────────────────────
    vectorstore = build_faiss_index(chunks, embeddings)

    # ── Done ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✅ Ingestion complete!")
    print(f"  📦 {len(chunks)} chunks indexed and ready for retrieval")
    print("  👉 Next step: run lab1_02_retrieval.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
