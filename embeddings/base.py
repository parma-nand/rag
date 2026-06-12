from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    @abstractmethod
    def client(self):
        raise NotImplementedError
