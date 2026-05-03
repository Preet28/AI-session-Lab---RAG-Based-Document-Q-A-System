# ─────────────────────────────────────────────────────────────────────────────
# lab1_03_rag_chain.py
# Step 3: Full RAG Pipeline — Retrieve + Generate with LangChain + Groq
#
# What this file does:
#   1. Loads the FAISS index
#   2. Retrieves relevant chunks for a user query
#   3. Passes chunks + query to Groq LLM (Llama 3.3 70B — free)
#   4. Forces grounded answers via system prompt
#   5. Returns cited answers with source metadata
#
# Prerequisites:
#   - Run lab1_01_ingest.py first
#   - Create a .env file with: GROQ_API_KEY=your_key_here
#   - Get free key at: https://console.groq.com (no credit card)
# ─────────────────────────────────────────────────────────────────────────────

import os
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

load_dotenv()                                       # loads GROQ_API_KEY from .env

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
VECTOR_STORE = os.path.join(BASE_DIR, "vector_store")


# ═════════════════════════════════════════════════════════════════════════════
# Load components
# ═════════════════════════════════════════════════════════════════════════════

def load_vectorstore() -> FAISS:
    """Load FAISS index from disk."""
    if not os.path.exists(VECTOR_STORE):
        raise FileNotFoundError(
            "❌ Vector store not found. Run lab1_01_ingest.py first."
        )
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    return FAISS.load_local(
        VECTOR_STORE,
        embeddings,
        allow_dangerous_deserialization=True
    )


def load_llm() -> ChatGroq:
    """
    Load Groq LLM — Llama 3.3 70B.

    Why Groq?
    - Completely free, no credit card required
    - OpenAI-compatible API (easy LangChain integration)
    - Llama 3.3 70B is a frontier-class open model
    - Extremely fast inference (LPU hardware — 300+ tokens/sec)

    Get your free API key at: https://console.groq.com
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "❌ GROQ_API_KEY not found.\n"
            "   Create a .env file in lab1_rag/ with:\n"
            "   GROQ_API_KEY=your_key_here\n"
            "   Get a free key at: https://console.groq.com"
        )

    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=api_key,
        temperature=0,                              # 0 = deterministic, factual answers
        max_tokens=512
    )


# ═════════════════════════════════════════════════════════════════════════════
# RAG Prompt
# ═════════════════════════════════════════════════════════════════════════════

# This is the most important part of any RAG system.
# The system prompt forces the model to:
#   1. Answer ONLY from retrieved context (no hallucination from training data)
#   2. Cite the source document for every claim
#   3. Admit when it doesn't know (instead of guessing)
#
# Without this prompt, the model may answer from its training data
# even when the retrieved context contains the correct answer.

RAG_PROMPT_TEMPLATE = """You are an expert assistant for IPL 2025 cricket questions.

Use ONLY the context provided below to answer the question.
Do NOT use any knowledge from your training data.
If the answer is not found in the context, respond with:
"I don't have enough information in the provided documents to answer this."

For every fact you state, mention which source it came from.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER (based only on the context above):"""


# ═════════════════════════════════════════════════════════════════════════════
# Build RAG chain
# ═════════════════════════════════════════════════════════════════════════════

def format_docs(docs) -> str:
    """
    Formats retrieved chunks into a single context string for the LLM.
    Includes source metadata so the model can cite it.
    """
    formatted = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("name") or doc.metadata.get("source", "unknown")
        dtype  = doc.metadata.get("type", "unknown")
        page   = doc.metadata.get("page", "")
        page_str = f" | Page {page}" if page else ""

        formatted.append(
            f"[Source {i}: {source} ({dtype}{page_str})]\n"
            f"{doc.page_content}"
        )

    return "\n\n---\n\n".join(formatted)


def build_rag_chain(vectorstore: FAISS, llm: ChatGroq):
    """
    Builds the full RAG chain using LangChain LCEL (pipe syntax).

    Chain flow:
        user query
            │
            ▼
        retriever.invoke(query)   → top-4 relevant chunks
            │
            ▼
        format_docs(chunks)       → formatted context string
            │
            ▼
        ChatPromptTemplate        → system prompt + context + query
            │
            ▼
        ChatGroq (Llama 3.3 70B)  → grounded answer
            │
            ▼
        StrOutputParser           → plain text response
    """
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}                      # retrieve top 4 chunks
    )

    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    # LCEL chain using pipe (|) operator
    rag_chain = (
        {
            "context":  retriever | format_docs,    # retrieve → format
            "question": RunnablePassthrough()        # pass query through unchanged
        }
        | prompt                                    # inject into prompt template
        | llm                                       # send to Groq LLM
        | StrOutputParser()                         # extract text from response
    )

    return rag_chain, retriever


# ═════════════════════════════════════════════════════════════════════════════
# Query function (with source display)
# ═════════════════════════════════════════════════════════════════════════════

def ask(rag_chain, retriever, question: str) -> dict:
    """
    Ask a question through the full RAG pipeline.
    Returns both the answer and the source chunks used.
    """
    # Get retrieved chunks (for display)
    retrieved_chunks = retriever.invoke(question)

    # Get LLM answer
    answer = rag_chain.invoke(question)

    return {
        "question":         question,
        "answer":           answer,
        "retrieved_chunks": retrieved_chunks
    }


def print_response(result: dict) -> None:
    """Pretty-print a RAG response with sources."""
    print("\n" + "═" * 60)
    print(f"❓ Question: {result['question']}")
    print("─" * 60)
    print(f"💬 Answer:\n{result['answer']}")
    print("─" * 60)
    print("📚 Retrieved from:")
    for i, chunk in enumerate(result["retrieved_chunks"], start=1):
        source = chunk.metadata.get("name") or chunk.metadata.get("source", "unknown")
        dtype  = chunk.metadata.get("type", "")
        page   = chunk.metadata.get("page", "")
        page_str = f" | p.{page}" if page else ""
        print(f"   [{i}] {source} ({dtype}{page_str})")
    print("═" * 60)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN — Demo questions
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  LAB 1 — Step 3: RAG Chain (LangChain + Groq)")
    print("  IPL 2025 · RAG Document Q&A System")
    print("=" * 60)

    # Load components
    print("\n⏳ Loading components...")
    vectorstore = load_vectorstore()
    llm         = load_llm()
    print("✅ All components loaded\n")

    # Build RAG chain
    rag_chain, retriever = build_rag_chain(vectorstore, llm)

    # ── Demo questions — model cannot answer these from training data ─────────
    demo_questions = [
        "Who won IPL 2025?",
        "Why was IPL 2025 suspended in May 2025?",
        "Who scored the most runs in IPL 2025?",
        "Where was the IPL 2025 final played?",
        "Who were the defending champions going into IPL 2025?",
    ]

    print("🏏 Running RAG pipeline on IPL 2025 questions...\n")

    for question in demo_questions:
        result = ask(rag_chain, retriever, question)
        print_response(result)

    # ── Interactive mode ──────────────────────────────────────────────────────
    print("\n\n💬 Interactive Mode — Ask your own IPL 2025 questions!")
    print("   Type 'quit' to exit\n")

    while True:
        user_q = input("Your question: ").strip()
        if user_q.lower() in ("quit", "exit", "q"):
            break
        if not user_q:
            continue
        result = ask(rag_chain, retriever, user_q)
        print_response(result)

    print("\n✅ Step 3 complete!")
    print("👉 Next step: run lab1_04_evaluate.py")


if __name__ == "__main__":
    main()
