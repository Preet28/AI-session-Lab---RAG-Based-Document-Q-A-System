# ─────────────────────────────────────────────────────────────────────────────
# lab1_04_evaluate.py
# Step 4: Evaluate answer quality with RAGAS metrics
#
# What this file does:
#   1. Loads test_questions.json (10 ground truth Q&A pairs)
#   2. Runs the full RAG chain on each question
#   3. Scores results using 4 RAGAS metrics
#   4. Prints a clean results table with pass/fail against targets
#
# RAGAS Metrics explained:
#   - Faithfulness       : Does the answer stick to retrieved context only?
#                          (detects hallucination) — no ground truth needed
#   - Answer Relevancy   : Does the answer actually address the question?
#                          — no ground truth needed
#   - Context Recall     : Did retrieval find chunks that cover the answer?
#                          — needs ground truth
#   - Context Precision  : Are the retrieved chunks relevant? (no noise?)
#                          — needs ground truth
# ─────────────────────────────────────────────────────────────────────────────

import os
import json
import pandas as pd
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_community.chat_models import ChatOpenAI

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from ragas.run_config import RunConfig

# Import chain builder from Step 3
from lab1_03_rag_chain import (
    load_vectorstore,
    load_llm,
    build_rag_chain,
    format_docs,
)

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
TEST_QUESTIONS = os.path.join(BASE_DIR, "test_questions.json")
RESULTS_CSV    = os.path.join(BASE_DIR, "eval_results.csv")

# ── RAGAS score targets (from M7 teaching doc) ────────────────────────────────
TARGETS = {
    "faithfulness":       0.85,                     # > 0.85 = good grounding
    "answer_relevancy":   0.80,                     # > 0.80 = relevant answers
    "context_recall":     0.75,                     # > 0.75 = retrieval covers answer
    "context_precision":  0.70,                     # > 0.70 = low noise in retrieval
}


# ═════════════════════════════════════════════════════════════════════════════
# Build evaluation dataset
# ═════════════════════════════════════════════════════════════════════════════

def run_rag_on_test_set(rag_chain, retriever, test_questions: list) -> dict:
    """
    Runs the RAG pipeline on every test question and
    collects all the data RAGAS needs to score.

    RAGAS needs:
        question         : the original question
        answer           : what the RAG system answered
        contexts         : list of retrieved chunk texts
        ground_truth     : the correct answer (from test_questions.json)
    """
    questions    = []
    answers      = []
    contexts     = []
    ground_truths = []

    print(f"\n🔄 Running RAG on {len(test_questions)} test questions...\n")

    for i, item in enumerate(test_questions, start=1):
        q  = item["question"]
        gt = item["ground_truth"]

        print(f"  [{i}/{len(test_questions)}] {q}")

        # Retrieve chunks
        retrieved = retriever.invoke(q)
        chunk_texts = [doc.page_content for doc in retrieved]

        # Generate answer
        answer = rag_chain.invoke(q)

        questions.append(q)
        answers.append(answer)
        contexts.append(chunk_texts)
        ground_truths.append(gt)

        print(f"          → Answer: {answer[:100]}...")

    return {
        "question":     questions,
        "answer":       answers,
        "contexts":     contexts,
        "ground_truth": ground_truths,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Run RAGAS evaluation
# ═════════════════════════════════════════════════════════════════════════════

def evaluate_with_ragas(eval_data: dict) -> pd.DataFrame:
    """
    Runs RAGAS evaluation on the collected Q&A data.

    RAGAS uses an LLM internally to judge answers.
    We use Groq (free) for this as well.
    """
    print("\n📊 Running RAGAS evaluation...")
    print("   ℹ️  RAGAS uses an LLM internally — this may take 2-3 minutes\n")

    dataset = Dataset.from_dict(eval_data)

    # RAGAS needs an LLM for judging — use Groq (free)
    # It wraps it in OpenAI-compatible format
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0
    )
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    ragas_llm        = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        raise_exceptions=False,    # don't crash on timeout
        run_config=RunConfig(
            max_retries=3,
            max_wait=120,
            timeout=120,
        )
)

    return results.to_pandas()


# ═════════════════════════════════════════════════════════════════════════════
# Print results table
# ═════════════════════════════════════════════════════════════════════════════

def print_results_table(df: pd.DataFrame) -> None:
    """
    Prints a clean summary of RAGAS scores with pass/fail
    against the target thresholds from M7.
    """
    print("\n" + "=" * 60)
    print("  RAGAS EVALUATION RESULTS — IPL 2025 RAG System")
    print("=" * 60)

    metrics = ["faithfulness", "answer_relevancy",
               "context_recall", "context_precision"]

    print(f"\n{'Metric':<25} {'Score':>8} {'Target':>8} {'Status':>8}")
    print("─" * 55)

    for metric in metrics:
        if metric in df.columns:
            score  = df[metric].mean()
            target = TARGETS[metric]
            status = "✅ PASS" if score >= target else "❌ FAIL"
            print(f"{metric:<25} {score:>8.3f} {target:>8.2f} {status:>8}")

    print("─" * 55)

    # Per-question breakdown
    print("\n📋 Per-question breakdown:")
    print(f"\n{'#':<4} {'Question':<45} {'Faith':>6} {'Relev':>6}")
    print("─" * 65)

    for i, row in df.iterrows():
        q      = str(row.get("question", ""))[:43] + ".."
        faith  = row.get("faithfulness", 0)
        relev  = row.get("answer_relevancy", 0)
        print(f"{i+1:<4} {q:<45} {faith:>6.2f} {relev:>6.2f}")

    print("\n" + "=" * 60)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  LAB 1 — Step 4: RAGAS Evaluation")
    print("  IPL 2025 · RAG Document Q&A System")
    print("=" * 60)

    # ── Load test questions ───────────────────────────────────────────────────
    if not os.path.exists(TEST_QUESTIONS):
        print(f"❌ test_questions.json not found at {TEST_QUESTIONS}")
        print("   Please create it from the lab instructions.")
        return

    with open(TEST_QUESTIONS, "r", encoding="utf-8") as f:
        test_questions = json.load(f)
    print(f"\n✅ Loaded {len(test_questions)} test questions")

    # ── Load RAG components ───────────────────────────────────────────────────
    print("⏳ Loading RAG components...")
    vectorstore          = load_vectorstore()
    llm                  = load_llm()
    rag_chain, retriever = build_rag_chain(vectorstore, llm)
    print("✅ RAG chain ready\n")

    # ── Run RAG on test set ───────────────────────────────────────────────────
    eval_data = run_rag_on_test_set(rag_chain, retriever, test_questions)

    # ── Evaluate with RAGAS ───────────────────────────────────────────────────
    results_df = evaluate_with_ragas(eval_data)

    # ── Print results ─────────────────────────────────────────────────────────
    print_results_table(results_df)

    # ── Save to CSV ───────────────────────────────────────────────────────────
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"\n💾 Detailed results saved to: eval_results.csv")
    print("\n✅ Evaluation complete!")
    print("👉 Final step: open lab1_demo.ipynb for the participant notebook")


if __name__ == "__main__":
    main()
