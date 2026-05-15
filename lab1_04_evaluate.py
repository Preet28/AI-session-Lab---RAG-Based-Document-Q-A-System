"""
lab1_04_evaluate.py

Step 4: RAG Evaluation using RAGAS

This script demonstrates:
1. Running the RAG pipeline on a test dataset
2. Evaluating generated answers using RAGAS
3. Measuring retrieval and grounding quality
4. Saving evaluation results for analysis

Metrics evaluated:
    - Faithfulness
    - Answer Relevancy
    - Context Recall
    - Context Precision

Run AFTER:
    lab1_01_ingest.py
    lab1_02_retrieval.py
    lab1_03_rag_chain.py
"""

import json
import os

import pandas as pd

from dotenv import load_dotenv

from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Reuse retrieval and RAG pipeline components
from lab1_02_retrieval import retrieve

from lab1_03_rag_chain import (
    build_rag_chain,
    load_llm,
    load_vectorstore,
)


# =============================================================================
# Environment Setup
# =============================================================================

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TEST_QUESTIONS_PATH = os.path.join(
    BASE_DIR,
    "test_questions.json"
)

RESULTS_CSV_PATH = os.path.join(
    BASE_DIR,
    "eval_results.csv"
)


# =============================================================================
# Target Scores
# =============================================================================

"""
These targets provide a simple benchmark for evaluating
overall RAG system quality.
"""

TARGETS = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.80,
    "context_recall": 0.75,
    "context_precision": 0.70,
}


# =============================================================================
# Generate Answers on Evaluation Set
# =============================================================================

def run_rag_on_test_set(
    rag_chain,
    vectorstore,
    test_questions
):
    """
    Run the RAG pipeline on all evaluation questions.

    For each question:
        1. Retrieve supporting chunks
        2. Generate an answer
        3. Store context and ground truth

    Returns:
        Dictionary compatible with RAGAS Dataset format
    """

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    print(
        f"\nRunning evaluation on "
        f"{len(test_questions)} questions...\n"
    )

    for index, item in enumerate(
        test_questions,
        start=1
    ):

        question = item["question"]
        ground_truth = item["ground_truth"]

        print(
            f"[{index}/{len(test_questions)}] "
            f"{question}"
        )

        # Retrieve supporting chunks
        retrieved_documents = retrieve(
            question,
            vectorstore,
            k=6
        )

        retrieved_contexts = [
            document.page_content
            for document in retrieved_documents
        ]

        # Generate answer
        answer = rag_chain(question)

        questions.append(question)
        answers.append(answer)
        contexts.append(retrieved_contexts)
        ground_truths.append(ground_truth)

        print(
            f"Generated Answer: "
            f"{answer[:100]}..."
        )

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }


# =============================================================================
# RAGAS Evaluation
# =============================================================================

def evaluate_with_ragas(eval_data):
    """
    Evaluate generated responses using RAGAS.

    Metrics:
        Faithfulness:
            Is the answer grounded in retrieved context?

        Answer Relevancy:
            Does the answer address the question?

        Context Recall:
            Was the necessary information retrieved?

        Context Precision:
            Was retrieved context mostly useful?
    """

    print("\nRunning RAGAS evaluation...")
    print("This may take several minutes.\n")

    dataset = Dataset.from_dict(eval_data)

    from ragas.embeddings import (
        LangchainEmbeddingsWrapper
    )

    from ragas.llms import (
        LangchainLLMWrapper
    )

    # LLM used internally by RAGAS for evaluation
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0
    )

    # Embedding model used for semantic similarity
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5"
    )

    ragas_llm = LangchainLLMWrapper(llm)

    ragas_embeddings = (
        LangchainEmbeddingsWrapper(
            embeddings
        )
    )

    results = evaluate(
        dataset=dataset,

        metrics=[
            faithfulness,
            answer_relevancy,
            context_recall,
            context_precision
        ],

        llm=ragas_llm,
        embeddings=ragas_embeddings,

        raise_exceptions=False,

        run_config=RunConfig(
            max_retries=5,
            timeout=180,

            # Important:
            # Avoids parallel API overload and rate limits
            max_workers=1
        )
    )

    return results.to_pandas()


# =============================================================================
# Display Evaluation Results
# =============================================================================

def print_results_table(results_dataframe):
    """
    Display evaluation summary and per-question metrics.
    """

    print("\n" + "=" * 70)
    print("RAGAS Evaluation Results")
    print("=" * 70)

    print(
        f"\n{'Metric':<25}"
        f"{'Score':>10}"
        f"{'Target':>10}"
        f"{'Status':>12}"
    )

    print("-" * 60)

    for metric_name in TARGETS:

        if metric_name in results_dataframe.columns:

            score = (
                results_dataframe[metric_name]
                .mean()
            )

            target = TARGETS[metric_name]

            status = (
                "PASS"
                if score >= target
                else "FAIL"
            )

            print(
                f"{metric_name:<25}"
                f"{score:>10.3f}"
                f"{target:>10.2f}"
                f"{status:>12}"
            )

    print("-" * 60)

    print("\nPer-Question Breakdown:\n")

    print(
        f"{'#':<5}"
        f"{'Question':<45}"
        f"{'Faith':>10}"
        f"{'Relev':>10}"
    )

    print("-" * 75)

    for index, row in results_dataframe.iterrows():

        question = (
            str(row.get("question", ""))[:43]
            + ".."
        )

        faithfulness_score = row.get(
            "faithfulness",
            0
        )

        relevancy_score = row.get(
            "answer_relevancy",
            0
        )

        print(
            f"{index + 1:<5}"
            f"{question:<45}"
            f"{faithfulness_score:>10.2f}"
            f"{relevancy_score:>10.2f}"
        )

    print("\n" + "=" * 70)


# =============================================================================
# Main
# =============================================================================

def main():

    print("=" * 70)
    print("LAB 1 — Step 4: RAGAS Evaluation")
    print("=" * 70)

    if not os.path.exists(TEST_QUESTIONS_PATH):

        print(
            "Evaluation dataset not found: "
            "test_questions.json"
        )

        return

    with open(
        TEST_QUESTIONS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        test_questions = json.load(file)

    print(
        f"\nLoaded "
        f"{len(test_questions)} "
        f"evaluation questions"
    )

    print("\nLoading system components...")

    vectorstore = load_vectorstore()

    llm = load_llm()

    rag_chain = build_rag_chain(
        vectorstore,
        llm
    )

    print("Components loaded successfully\n")

    # Run evaluation pipeline
    evaluation_data = run_rag_on_test_set(
        rag_chain,
        vectorstore,
        test_questions
    )

    # Compute RAGAS metrics
    results_dataframe = evaluate_with_ragas(
        evaluation_data
    )

    # Display results
    print_results_table(results_dataframe)

    # Save evaluation results
    results_dataframe.to_csv(
        RESULTS_CSV_PATH,
        index=False
    )

    print(
        f"\nEvaluation results saved to:\n"
        f"{RESULTS_CSV_PATH}"
    )

    print("\nRAG evaluation completed successfully")


if __name__ == "__main__":
    main()