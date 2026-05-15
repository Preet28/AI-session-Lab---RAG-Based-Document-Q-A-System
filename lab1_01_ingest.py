import json
import os

import requests
from bs4 import BeautifulSoup
# from tqdm import tqdm

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# =============================================================================
# Configuration
# =============================================================================

PDF_PATH = "data/pdfs/ipl_2025_wikipedia.pdf"

HTML_SOURCES = {
    # "ipl_2025_tournament":
    #     "https://en.wikipedia.org/wiki/2025_Indian_Premier_League",

    "ipl_general":
        "https://en.wikipedia.org/wiki/Indian_Premier_League",

    "rcb_team":
        "https://en.wikipedia.org/wiki/Royal_Challengers_Bangalore",

    "ipl_2025_suspension":
        "https://en.wikipedia.org/wiki/2025_Indian_Premier_League#Suspension",
}

VECTOR_DB_PATH = "vector_store"


# =============================================================================
# HTML Cleaning
# =============================================================================

def clean_html(html: str) -> str:
    """
    Clean raw HTML content by removing noisy elements such as:
    - scripts and styles
    - navigation bars
    - references/citations
    - short irrelevant lines

    Returns:
        Cleaned plain text suitable for chunking and embedding.
    """

    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content HTML elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Remove citations and reference markers
    for ref in soup.find_all(["sup", "cite"]):
        ref.decompose()

    # Extract visible text
    text = soup.get_text(separator="\n")

    cleaned_lines = []

    for line in text.split("\n"):
        line = line.strip()

        # Skip extremely short/noisy lines
        if len(line) < 30:
            continue

        # Remove citation/archive metadata
        if any(keyword in line for keyword in [
            "Retrieved",
            "Archived",
            "ISBN",
            "doi"
        ]):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# =============================================================================
# PDF Loading
# =============================================================================

def load_pdf() -> list:
    """
    Load PDF pages using PyPDFLoader.

    Each page is converted into a LangChain Document object
    with metadata for source tracking.
    """

    print("\nParsing PDF documents...")

    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()

    documents = []

    for page_number, page in enumerate(pages, start=1):

        documents.append(
            Document(
                page_content=page.page_content,
                metadata={
                    "source": "ipl_2025_pdf",
                    "type": "pdf",
                    "page": page_number,
                }
            )
        )

    print(f"Loaded {len(documents)} PDF pages")

    return documents


# =============================================================================
# HTML Loading
# =============================================================================

def load_html() -> list:
    """
    Fetch and clean HTML pages from configured URLs.

    Returns:
        List of LangChain Document objects.
    """

    print("\nFetching HTML pages...")

    documents = []

    for source_name, url in HTML_SOURCES.items():

        try:
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0 Safari/537.36"
                )
            }

            response = requests.get(
                url,
                headers=headers,
                timeout=10
            )

            response.raise_for_status()

            cleaned_text = clean_html(response.text)

            documents.append(
                Document(
                    page_content=cleaned_text,
                    metadata={
                        "source": source_name,
                        "type": "html",
                        "url": url,
                    }
                )
            )

            print(f"Loaded and cleaned: {source_name}")

        except Exception as error:
            print(f"Failed to fetch {source_name}: {error}")

    print(f"Loaded {len(documents)} HTML documents")

    return documents


# =============================================================================
# Document Chunking
# =============================================================================

def chunk_documents(documents: list) -> list:
    """
    Split large documents into smaller overlapping chunks.

    RecursiveCharacterTextSplitter preserves semantic continuity
    better than fixed-size splitting.

    Returns:
        List of chunked LangChain Document objects.
    """

    print("\nChunking documents...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150,
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    return chunks


# =============================================================================
# Embedding Model
# =============================================================================

def create_embeddings():
    """
    Load open-source embedding model.

    BGE embeddings provide strong semantic retrieval performance
    for RAG pipelines.
    """

    print("\nLoading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5"
    )

    print("Embedding model loaded")

    return embeddings


# =============================================================================
# FAISS Vector Store
# =============================================================================

def build_vector_store(chunks: list, embeddings):
    """
    Create and persist FAISS vector index.

    FAISS enables efficient semantic similarity search
    over embedded document chunks.
    """

    print("\nBuilding FAISS vector index...")

    vectorstore = FAISS.from_documents(chunks, embeddings)

    vectorstore.save_local(VECTOR_DB_PATH)

    print(f"Vector store saved to: {VECTOR_DB_PATH}")

    return vectorstore


# =============================================================================
# Main Pipeline
# =============================================================================

def main():

    print("=" * 70)
    print("LAB 1 — Step 1: Document Ingestion Pipeline")
    print("=" * 70)

    # Load multi-format corpus
    pdf_documents = load_pdf()
    html_documents = load_html()

    all_documents = pdf_documents + html_documents

    print(f"\nTotal documents loaded: {len(all_documents)}")

    # Chunk documents
    chunks = chunk_documents(all_documents)

    # Display sample chunks for inspection/debugging
    print("\nSample Chunks:\n")

    for i in range(min(3, len(chunks))):

        print("-" * 70)
        print(chunks[i].page_content[:500])
        print()

    # Generate embeddings
    embeddings = create_embeddings()

    # Build FAISS vector store
    build_vector_store(chunks, embeddings)

    # Save corpus statistics
    summary = {
        "total_documents": len(all_documents),
        "total_chunks": len(chunks),
    }

    with open("corpus_summary.json", "w") as file:
        json.dump(summary, file, indent=2)

    print("\nIngestion pipeline completed successfully")
    print("Next step: lab1_02_retrieval.py")


if __name__ == "__main__":
    main()