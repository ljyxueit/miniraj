from abc import ABC, abstractmethod
from typing import List
from miniraj.document.schema import Chunk, SearchResult


class BaseRetriever(ABC):
     """Abstract base for all retrievers."""

     @abstractmethod
     def build_index(self, chunks: List[Chunk]):
         ...

     @abstractmethod
     def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
         ...
