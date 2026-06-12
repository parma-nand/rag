import asyncio
from evaluation.ragas_eval import RAGASEvaluator


async def run_benchmark() -> dict[str, float]:
    evaluator = RAGASEvaluator()
    return await evaluator.evaluate()


if __name__ == "__main__":
    print(asyncio.run(run_benchmark()))
