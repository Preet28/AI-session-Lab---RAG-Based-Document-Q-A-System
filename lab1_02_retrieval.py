# ─────────────────────────────────────────────────────────────────────────────
# lab1_02_retrieval.py
# Step 2: Semantic Search — query the FAISS index directly
#
# What this file does:
#   1. Loads the FAISS index built in Step 1
#   2. Takes a natural language query
#   3. Embeds the query using the same model as ingestion
#   4. Returns top-k most semantically similar chunks with scores
#   5. Demonstrates metadata filtering (bonus)
#
# Run AFTER lab1_01_ingest.py
# ─────────────────────────────────────────────────────────────────────────────

import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
VECTOR_STORE = os.path.join(BASE_DIR, "vector_store")


# ═════════════════════════════════════════════════════════════════════════════
# Load index
# ═════════════════════════════════════════════════════════════════════════════

def load_vectorstore() -> FAISS:
    """Load the FAISS index saved during ingestion."""
    if not os.path.exists(VECTOR_STORE):
        raise FileNotFoundError(
            "❌ Vector store not found.\n"
            "   Please run lab1_01_ingest.py first."
        )

    print("📦 Loading FAISS index from disk...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    vectorstore = FAISS.load_local(
        VECTOR_STORE,
        embeddings,
        allow_dangerous_deserialization=True        # safe — our own files
    )
    print("✅ Index loaded successfully\n")
    return vectorstore


# ═════════════════════════════════════════════════════════════════════════════
# Core retrieval function
# ═════════════════════════════════════════════════════════════════════════════

def semantic_search(vectorstore: FAISS,
                    query: str,
                    top_k: int = 4) -> list:
    """
    Embeds the query and finds the top-k most similar chunks.

    How it works:
    - Query text → embedding vector (384 dimensions)
    - FAISS compares this vector against all stored chunk vectors
    - Returns chunks ranked by cosine similarity (higher = more relevant)

    Args:
        vectorstore : loaded FAISS index
        query       : natural language question
        top_k       : number of chunks to retrieve (default 4)

    Returns:
        List of (Document, score) tuples, sorted by relevance
    """
    results = vectorstore.similarity_search_with_score(query, k=top_k)
    return results


def print_results(query: str, results: list) -> None:
    """Pretty-print retrieval results for the lab demo."""
    print("─" * 60)
    print(f"🔍 Query: {query}")
    print(f"📋 Top {len(results)} retrieved chunks:")
    print("─" * 60)

    for rank, (doc, score) in enumerate(results, start=1):
        meta   = doc.metadata
        source = meta.get("name") or meta.get("source", "unknown")
        dtype  = meta.get("type", "unknown")
        page   = meta.get("page", "—")

        # Lower score = more similar in FAISS L2 distance
        # Convert to a 0–1 similarity for easier reading
        similarity = round(1 / (1 + score), 3)

        print(f"\n  Rank {rank}  |  Source: {source}  |  Type: {dtype}  |  Page: {page}")
        print(f"  Similarity score: {similarity}")
        print(f"  Content preview:")
        # Show first 300 characters of the chunk
        preview = doc.page_content[:300].replace("\n", " ")
        print(f"  '{preview}...'")

    print("\n" + "─" * 60)


# ═════════════════════════════════════════════════════════════════════════════
# BONUS — Metadata filtering
# ═════════════════════════════════════════════════════════════════════════════

def filtered_search(vectorstore: FAISS,
                    query: str,
                    filter_type: str,
                    top_k: int = 3) -> list:
    """
    Retrieves chunks only from a specific document type (pdf or html).

    Why metadata filtering matters:
    - In production RAG, you may have multiple document types
    - A user might want answers only from official PDFs (not Wikipedia)
    - Filtering lets you restrict retrieval to trusted/relevant sources

    Args:
        filter_type : "pdf" or "html"
    """
    results = vectorstore.similarity_search_with_score(
        query,
        k=top_k,
        filter={"type": filter_type}                # metadata filter
    )
    return results


# ═════════════════════════════════════════════════════════════════════════════
# MAIN — Demo queries
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  LAB 1 — Step 2: Semantic Search Demo")
    print("  IPL 2025 · RAG Document Q&A System")
    print("=" * 60 + "\n")

    vectorstore = load_vectorstore()

    # ── Demo queries ──────────────────────────────────────────────────────────
    # These are questions the LLM cannot answer from training data alone
    demo_queries = [
        "Who won IPL 2025?",
        "Why was IPL 2025 suspended in May?",
        "Who scored the most runs in IPL 2025?",
        "Where was the IPL 2025 final played?",
    ]

    for query in demo_queries:
        results = semantic_search(vectorstore, query, top_k=3)
        print_results(query, results)
        print()

    # ── BONUS: Metadata filtering demo ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("  BONUS — Metadata Filtering Demo")
    print("=" * 60)

    bonus_query = "Who won the IPL 2025 title?"

    print("\n🔎 Searching only in PDF documents:")
    pdf_results = filtered_search(vectorstore, bonus_query, filter_type="pdf")
    print_results(bonus_query, pdf_results)

    print("\n🔎 Searching only in HTML documents:")
    html_results = filtered_search(vectorstore, bonus_query, filter_type="html")
    print_results(bonus_query, html_results)

    print("\n✅ Step 2 complete!")
    print("👉 Next step: run lab1_03_rag_chain.py")


if __name__ == "__main__":
    main()
