from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from services.rag_service import RAGService

logger = logging.getLogger(__name__)

EVAL_DATASET: list[dict[str, str]] = [
    {
        "question": "Where is Muhammad Ghulam Jillani currently working?",
        "ground_truth": "Muhammad Ghulam Jillani is currently working at PureLogics as a Senior Data Scientist and Machine Learning Software Engineer specializing in Generative AI, since December 2024.",
    },
    {
        "question": "What are the key technical skills of Muhammad Ghulam Jillani?",
        "ground_truth": "Key skills include Python, TensorFlow, PyTorch, LangChain, RAG, LangGraph, AWS SageMaker, GCP Vertex AI, vector databases like Pinecone and ChromaDB, and LLMs such as GPT, LLaMA, and Gemini.",
    },
    {
        "question": "What is Muhammad Ghulam Jillani's educational background?",
        "ground_truth": "He holds a Bachelor in Computer Science with a major in Artificial Intelligence and Computer Science from Institute of Management Sciences.",
    },
    {
        "question": "What notable projects has Muhammad Ghulam Jillani built?",
        "ground_truth": "Notable projects include a Health Assistance Application using Gemini 1.5 Pro and RAG, an AI-Powered Blog Generator using Llama 3.1 and AWS Bedrock, a Conversational AI Chatbot using GPT-4o and LangChain, and an AutoML Studio platform.",
    },
    {
        "question": "How much cost savings did Muhammad achieve at BLOCBELT?",
        "ground_truth": "At BLOCBELT, Muhammad's AI-driven SaaS and PaaS solutions resulted in $2 million in cost savings for clients.",
    },
]

class RAGASEvaluator:
    def __init__(self) -> None:
        self._pipeline: RAGService | None = None

    def set_pipeline(self, pipeline: RAGService) -> None:
        self._pipeline = pipeline

    async def evaluate(self) -> dict[str, float]:
        if self._pipeline is None:
            logger.error("RAGASEvaluator: pipeline not set.")
            return self._zero_metrics()
        try:
            # Build rows in the current async context
            rows = await self._build_rows()
            if not rows:
                logger.warning("No evaluation rows — check your retriever.")
                return self._zero_metrics()

            # Run ragas in a thread to avoid uvloop/nest_asyncio conflict
            loop = asyncio.get_event_loop()
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = await loop.run_in_executor(pool, self._run_ragas_sync, rows)
            return result

        except Exception as exc:
            logger.exception("RAGAS evaluation failed: %s", exc)
            return self._zero_metrics()

    def _run_ragas_sync(self, rows: list[dict[str, Any]]) -> dict[str, float]:
        """Runs inside a plain thread — no uvloop, nest_asyncio works fine."""
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        dataset = Dataset.from_list(rows)
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )

        return {
            "faithfulness":      round(float(result["faithfulness"]), 4),
            "answer_relevancy":  round(float(result["answer_relevancy"]), 4),
            "context_precision": round(float(result["context_precision"]), 4),
            "context_recall":    round(float(result["context_recall"]), 4),
        }

    async def _build_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for item in EVAL_DATASET:
            question = item["question"]
            ground_truth = item["ground_truth"]
            try:
                response = await self._pipeline.ask(question)  # type: ignore[union-attr]
                answer = response.answer
                contexts = response.contexts
            except Exception as exc:
                logger.warning("Pipeline error for %r: %s", question, exc)
                answer = ""
                contexts = []

            rows.append({
                "question":     question,
                "answer":       answer,
                "contexts":     contexts,
                "ground_truth": ground_truth,
            })
            logger.info("eval_row question=%s n_contexts=%d", question, len(contexts))
        return rows

    @staticmethod
    def _zero_metrics() -> dict[str, float]:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
        }


def format_eval_report(metrics: dict[str, Any]) -> dict[str, Any]:
    return {"metrics": metrics, "status": "completed"}