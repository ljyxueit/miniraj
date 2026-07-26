import re
from typing import List
from miniraj.document.schema import Chunk


class TextChunker:
     """Split document text into chunks with configurable strategies."""

     def __init__(self, chunk_size: int = 512, overlap: int = 50, strategy: str = "sentence"):
         self.chunk_size = chunk_size
         self.overlap = overlap
         self.strategy = strategy

     def chunk_text(self, text: str, source_file: str = "", page_num: int = 0) -> List[Chunk]:
         if self.strategy == "sentence":
             return self._sentence_chunk(text, source_file, page_num)
         elif self.strategy == "token":
             return self._token_chunk(text, source_file, page_num)
         elif self.strategy == "recursive":
             return self._recursive_chunk(text, source_file, page_num)
         else:
             raise ValueError(f"Unknown strategy: {self.strategy}")

     def _sentence_chunk(self, text: str, source_file: str, page_num: int) -> List[Chunk]:
         sentences = re.split(r'(?<=[。！？.!?])\s*', text)
         sentences = [s.strip() for s in sentences if s.strip()]
         
         chunks = []
         current = []
         current_len = 0
         chunk_id = 0

         for sent in sentences:
             sent_len = len(sent)
             if current_len + sent_len > self.chunk_size and current:
                 chunk_text = "".join(current)
                 chunks.append(Chunk(
                     text=chunk_text,
                     source_file=source_file,
                     page_num=page_num,
                     chunk_id=chunk_id,
                 ))
                 chunk_id += 1
                 overlap_sents = []
                 overlap_len = 0
                 for s in reversed(current):
                     if overlap_len + len(s) >= self.overlap:
                         break
                     overlap_sents.insert(0, s)
                     overlap_len += len(s)
                 current = overlap_sents
                 current_len = overlap_len
             current.append(sent)
             current_len += sent_len

         if current:
             chunk_text = "".join(current)
             chunks.append(Chunk(
                 text=chunk_text,
                 source_file=source_file,
                 page_num=page_num,
                 chunk_id=chunk_id,
             ))
         return chunks

     def _token_chunk(self, text: str, source_file: str, page_num: int) -> List[Chunk]:
         words = list(text)
         chunks = []
         for i in range(0, len(words), self.chunk_size - self.overlap):
             chunk_text = "".join(words[i:i + self.chunk_size])
             if not chunk_text.strip():
                 continue
             chunks.append(Chunk(
                 text=chunk_text,
                 source_file=source_file,
                 page_num=page_num,
                 chunk_id=len(chunks),
             ))
         return chunks

     def _recursive_chunk(self, text: str, source_file: str, page_num: int) -> List[Chunk]:
         paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
         chunks = []
         current = []
         current_len = 0
         chunk_id = 0

         for para in paragraphs:
             if current_len + len(para) > self.chunk_size and current:
                 chunk_text = "\n\n".join(current)
                 chunks.append(Chunk(
                     text=chunk_text,
                     source_file=source_file,
                     page_num=page_num,
                     chunk_id=chunk_id,
                 ))
                 chunk_id += 1
                 current = []
                 current_len = 0
             current.append(para)
             current_len += len(para)

         if current:
             chunk_text = "\n\n".join(current)
             chunks.append(Chunk(
                 text=chunk_text,
                 source_file=source_file,
                 page_num=page_num,
                 chunk_id=chunk_id,
             ))
         return chunks

     def chunk_document(self, text: str, source_file: str = "", page_map: dict = None) -> List[Chunk]:
         if page_map:
             all_chunks = []
             for page_num, page_text in sorted(page_map.items()):
                 all_chunks.extend(self.chunk_text(page_text, source_file, page_num))
             return all_chunks
         return self.chunk_text(text, source_file)
