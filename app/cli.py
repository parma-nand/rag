import argparse
import asyncio
from services.rag_service import RAGService
from app.config.settings import get_settings


async def run_eval() -> None:
    service = RAGService(get_settings())
    metrics = await service.evaluate()
    print(metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG project CLI")
    parser.add_argument("command", choices=["evaluate"], help="Command to execute")
    args = parser.parse_args()
    if args.command == "evaluate":
        asyncio.run(run_eval())


if __name__ == "__main__":
    main()
