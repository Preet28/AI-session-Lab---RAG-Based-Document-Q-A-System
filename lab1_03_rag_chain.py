"""
lab1_03_rag_chain.py

Step 3: Retrieval-Augmented Generation (RAG)

This script demonstrates:
1. Loading a FAISS vector store
2. Retrieving relevant document chunks
3. Constructing grounded prompts
4. Generating answers using an LLM
5. Returning source-aware responses

Run AFTER:
    lab1_01_ingest.py
    lab1_02_retrieval.py
"""

import os

from dotenv import load_dotenv

from langchain.prompts import ChatPromptTemplate

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq

# Reuse improved retrieval pipeline from Step 2
from lab1_02_retrieval import retrieve


# =============================================================================
# Environment Setup
# =============================================================================

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VECTOR_STORE_PATH = os.path.join(
    BASE_DIR,
    "vector_store"
)


# =============================================================================
# Load Vector Store
# =============================================================================

def load_vectorstore():
    """
    Load the FAISS vector store using the same embedding model
    used during ingestion.

    Consistent embeddings are critical for reliable retrieval.
    """

    if not os.path.exists(VECTOR_STORE_PATH):
        raise FileNotFoundError(
            "Vector store not found. "
            "Run lab1_01_ingest.py first."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5"
    )

    vectorstore = FAISS.load_local(
        VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


# =============================================================================
# Load LLM
# =============================================================================

def load_llm():
    """
    Initialize Groq-hosted Llama model.

    The model is accessed via API using the GROQ_API_KEY
    stored inside the .env file.
    """

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "Missing GROQ_API_KEY in .env file"
        )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=api_key,
        temperature=0,
        max_tokens=512
    )

    return llm


# =============================================================================
# Prompt Template
# =============================================================================

"""
Grounding is one of the most important concepts in RAG systems.

The prompt below explicitly instructs the model to:
    - use only retrieved context
    - avoid hallucinations
    - provide citations
"""

RAG_PROMPT_TEMPLATE = """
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
"""


# =============================================================================
# Document Formatting
# =============================================================================

def format_documents(documents):
    """
    Format retrieved documents into structured context blocks.

    Metadata such as source and page number are included
    to support traceability and source citation.
    """

    formatted_documents = []

    for index, document in enumerate(documents, start=1):

        source = document.metadata.get(
            "source",
            "unknown"
        )

        document_type = document.metadata.get(
            "type",
            "unknown"
        )

        page = document.metadata.get(
            "page",
            ""
        )

        page_text = f" | Page {page}" if page else ""

        formatted_documents.append(
            f"[Source {index}: "
            f"{source} ({document_type}{page_text})]\n"
            f"{document.page_content}"
        )

    return "\n\n---\n\n".join(formatted_documents)


# =============================================================================
# Retrieval Wrapper
# =============================================================================

def custom_retrieve(query, vectorstore):
    """
    Wrapper around the improved retrieval pipeline from Step 2.

    Retrieval includes:
        1. FAISS semantic search
        2. Cross-encoder reranking
        3. Lightweight refinement
    """

    return retrieve(
        query,
        vectorstore,
        k=6
    )


# =============================================================================
# Build RAG Pipeline
# =============================================================================

def build_rag_chain(vectorstore, llm):
    """
    Construct the RAG generation pipeline.

    Pipeline flow:
        User Query
            ↓
        Retrieve Context
            ↓
        Format Prompt
            ↓
        Generate Answer
    """

    prompt = ChatPromptTemplate.from_template(
        RAG_PROMPT_TEMPLATE
    )

    def rag_pipeline(question):

        # Retrieve relevant chunks
        documents = custom_retrieve(
            question,
            vectorstore
        )

        # Convert chunks into prompt-ready context
        context = format_documents(documents)

        # Inject context and question into template
        final_prompt = prompt.format(
            context=context,
            question=question
        )

        # Generate grounded response
        response = llm.invoke(final_prompt)

        return response.content

    return rag_pipeline


# =============================================================================
# Question Answering Interface
# =============================================================================

def ask_question(rag_chain, vectorstore, question):
    """
    Run end-to-end RAG inference.

    Returns:
        Question
        Generated answer
        Retrieved supporting documents
    """

    documents = custom_retrieve(
        question,
        vectorstore
    )

    answer = rag_chain(question)

    return {
        "question": question,
        "answer": answer,
        "documents": documents
    }


# =============================================================================
# Output Formatting
# =============================================================================

def print_response(result):
    """
    Display formatted RAG response with source references.
    """

    print("\n" + "=" * 70)

    print(f"Question: {result['question']}")

    print("-" * 70)

    print("Answer:\n")
    print(result["answer"])

    print("-" * 70)

    print("Retrieved Sources:")

    for index, document in enumerate(
        result["documents"],
        start=1
    ):

        source = document.metadata.get(
            "source",
            "unknown"
        )

        page = document.metadata.get(
            "page",
            ""
        )

        print(f"[{index}] {source} (p.{page})")

    print("=" * 70)


# =============================================================================
# Main
# =============================================================================

def main():

    print("=" * 70)
    print("LAB 1 — Step 3: Retrieval-Augmented Generation")
    print("=" * 70)

    print("\nLoading system components...")

    vectorstore = load_vectorstore()
    llm = load_llm()

    print("Components loaded successfully\n")

    rag_chain = build_rag_chain(
        vectorstore,
        llm
    )

    sample_questions = [
        "Who won IPL 2025?",
        "Why was IPL 2025 suspended?",
        "Who scored the most runs in IPL 2025?",
        "Where was the IPL 2025 final played?"
    ]

    # Demonstration queries
    for question in sample_questions:

        result = ask_question(
            rag_chain,
            vectorstore,
            question
        )

        print_response(result)

    # Interactive mode
    print("\nInteractive Question Mode")
    print("Type 'quit' or 'exit' to stop\n")

    while True:

        question = input("Your question: ")

        if question.lower() in ["quit", "exit"]:
            break

        result = ask_question(
            rag_chain,
            vectorstore,
            question
        )

        print_response(result)


if __name__ == "__main__":
    main()




















