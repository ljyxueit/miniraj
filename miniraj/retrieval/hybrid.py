from typing import List
from miniraj.document.schema import SearchResult
from miniraj.retrieval.dense import DenseRetriever
from miniraj.retrieval.sparse import BM25Retriever


class HybridRetriever:
     """Hybrid retrieval combining dense + sparse with RRF (Reciprocal Rank Fusion).
     
     Inspired by UltraRAG's hybrid_search.yaml pattern:
     - Two retriever instances (dense + bm25) run in parallel
     - Results are fused using RRF algorithm
     """

     def __init__(self, dense: DenseRetriever, sparse: BM25Retriever,
                  rrf_k: float = 60.0, dense_weight: float = 1.0, sparse_weight: float = 1.0):
         self.dense = dense
         self.sparse = sparse
         self.rrf_k = rrf_k
         self.dense_weight = dense_weight
         self.sparse_weight = sparse_weight

     def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
         dense_results = self.dense.search(query, top_k=top_k * 2)
         sparse_results = self.sparse.search(query, top_k=top_k * 2)
         return self._rrf_fuse(dense_results, sparse_results, top_k)

     def _rrf_fuse(self, dense: List[SearchResult], sparse: List[SearchResult],
                   top_k: int) -> List[SearchResult]:
         """Reciprocal Rank Fusion.
         
         score(d) = sum over systems S of 1 / (k + rank_S(d))
         """
         text_to_result = {}
         rrf_scores = {}

         for rank, r in enumerate(dense):
             key = r.text[:100]
             text_to_result[key] = r
             rrf_scores[key] = rrf_scores.get(key, 0.0) + self.dense_weight / (self.rrf_k + rank + 1)

         for rank, r in enumerate(sparse):
             key = r.text[:100]
             text_to_result[key] = r
             rrf_scores[key] = rrf_scores.get(key, 0.0) + self.sparse_weight / (self.rrf_k + rank + 1)

         sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)

         results = []
         for key in sorted_keys[:top_k]:
             r = text_to_result[key]
             r.score = rrf_scores[key]
             results.append(r)
         return results

     def search_separate(self, query: str, top_k: int = 5) -> dict:
         dense_results = self.dense.search(query, top_k=top_k)
         sparse_results = self.sparse.search(query, top_k=top_k)
         fused = self._rrf_fuse(dense_results, sparse_results, top_k)
         return {
             "dense": dense_results,
             "sparse": sparse_results,
             "fused": fused,
         }
