from abc import ABC, abstractmethod
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ChunkStrategy(ABC):
    @abstractmethod
    def split(self, text: str) -> list[str]:
        raise NotImplementedError


class RecursiveChunkStrategy(ChunkStrategy):
    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
        )

    def split(self, text: str) -> list[str]:
        return self.splitter.split_text(text)


class SlidingWindowChunkStrategy(ChunkStrategy):
    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        chunks: list[str] = []
        start = 0
        step = max(1, self.chunk_size - self.chunk_overlap)
        while start < len(text):
            chunks.append(text[start : start + self.chunk_size])
            start += step
        return chunks


class TokenChunkStrategy(RecursiveChunkStrategy):
    pass


class SemanticChunkStrategy(RecursiveChunkStrategy):
    pass
