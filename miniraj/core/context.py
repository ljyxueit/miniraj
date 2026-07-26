from dataclasses import dataclass, field
from typing import Optional
from miniraj.document.schema import Document, Chunk, SearchResult


@dataclass
class RAGContext:
     """Unified data flow object that passes through the entire pipeline."""
     query: str = ""
     documents: list = field(default_factory=list)
     chunks: list = field(default_factory=list)
     images: list = field(default_factory=list)
     dense_results: list = field(default_factory=list)
     sparse_results: list = field(default_factory=list)
     fused_results: list = field(default_factory=list)
     reranked_results: list = field(default_factory=list)
     answer: str = ""
     ground_truth: list = field(default_factory=list)

     def get_top_passages(self, k: int = 3) -> list:
         src = self.reranked_results or self.fused_results or self.dense_results
         return src[:k]
