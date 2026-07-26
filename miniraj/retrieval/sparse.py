import os
import pickle
from typing import List
from miniraj.document.schema import Chunk, SearchResult
from miniraj.retrieval.base import BaseRetriever


class BM25Retriever(BaseRetriever):
     """Sparse retrieval using BM25 with Chinese-friendly tokenization."""

     def __init__(self, lang: str = "zh"):
         self.lang = lang
         self._bm25 = None
         self._chunks: List[Chunk] = []
         self._corpus: List[str] = []

     def _tokenize(self, text: str) -> List[str]:
         if self.lang == "zh":
             import jieba
             return list(jieba.cut(text))
         return text.lower().split()

     def build_index(self, chunks: List[Chunk]):
         from rank_bm25 import BM25Okapi
         self._chunks = chunks
         self._corpus = [c.text for c in chunks]
         tokenized = [self._tokenize(t) for t in self._corpus]
         self._bm25 = BM25Okapi(tokenized)
         print(f"    BM25 index built: {len(chunks)} documents")

     def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
         if self._bm25 is None:
             raise RuntimeError("Index not built. Call build_index() first.")
         q_tokens = self._tokenize(query)
         scores = self._bm25.get_scores(q_tokens)

         top_indices = sorted(
             range(len(scores)), key=lambda i: scores[i], reverse=True
         )[:top_k]

         results = []
         for idx in top_indices:
             chunk = self._chunks[idx]
             results.append(SearchResult(
                 text=chunk.text,
                 score=float(scores[idx]),
                 source_file=chunk.source_file,
                 page_num=chunk.page_num,
                 chunk_id=chunk.chunk_id,
             ))
         return results

     def save(self, path: str):
         os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
         with open(path, "wb") as f:
             pickle.dump({"bm25": self._bm25, "chunks": self._chunks, "corpus": self._corpus}, f)

     def load(self, path: str):
         with open(path, "rb") as f:
             data = pickle.load(f)
         self._bm25 = data["bm25"]
         self._chunks = data["chunks"]
         self._corpus = data["corpus"]
