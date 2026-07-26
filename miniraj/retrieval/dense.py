import os
import numpy as np
from typing import List
from miniraj.document.schema import Chunk, SearchResult
from miniraj.retrieval.base import BaseRetriever


class DenseRetriever(BaseRetriever):
     """Dense retrieval using sentence-transformers + FAISS."""

     def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", device: str = "cpu",
                  index_path: str = None, cache_dir: str = None):
         self.model_name = model_name
         self.device = device
         self.index_path = index_path
         self.cache_dir = cache_dir
         self._model = None
         self._index = None
         self._chunks: List[Chunk] = []

     def _lazy_load_model(self):
         if self._model is not None:
             return
         from sentence_transformers import SentenceTransformer
         self._model = SentenceTransformer(
             self.model_name,
             device=self.device,
             cache_folder=self.cache_dir,
         )

     def build_index(self, chunks: List[Chunk]):
         self._lazy_load_model()
         self._chunks = chunks
         texts = [c.text for c in chunks]
         print(f"    Encoding {len(texts)} passages...")
         embeddings = self._model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
         dim = embeddings.shape[1]

         import faiss
         self._index = faiss.IndexFlatIP(dim)
         self._index.add(embeddings.astype(np.float32))
         print(f"    FAISS index built: {self._index.ntotal} vectors, dim={dim}")

         if self.index_path:
             os.makedirs(os.path.dirname(self.index_path) or ".", exist_ok=True)
             faiss.write_index(self._index, self.index_path)

     def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
         self._lazy_load_model()
         if self._index is None:
             raise RuntimeError("Index not built. Call build_index() first.")
         q_emb = self._model.encode([query], normalize_embeddings=True).astype(np.float32)
         scores, indices = self._index.search(q_emb, top_k)

         results = []
         for score, idx in zip(scores[0], indices[0]):
             chunk = self._chunks[idx]
             results.append(SearchResult(
                 text=chunk.text,
                 score=float(score),
                 source_file=chunk.source_file,
                 page_num=chunk.page_num,
                 chunk_id=chunk.chunk_id,
             ))
         return results

     def load_index(self, chunks: List[Chunk], index_path: str):
         import faiss
         self._chunks = chunks
         self._index = faiss.read_index(index_path)
