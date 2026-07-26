from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ImageRef:
     """Extracted image from a document."""
     path: str
     page_num: int
     caption: str = ""


@dataclass
class Chunk:
     """A chunk of text from a document."""
     text: str
     source_file: str
     page_num: int
     chunk_id: int = 0
     metadata: dict = field(default_factory=dict)


@dataclass
class Document:
     """A parsed document containing text chunks and images."""
     source_path: str
     chunks: list = field(default_factory=list)
     images: list = field(default_factory=list)
     metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
     """A single retrieved passage with score."""
     text: str
     score: float
     source_file: str = ""
     page_num: int = 0
     chunk_id: int = 0
     image_paths: list = field(default_factory=list)

     def __lt__(self, other):
         return self.score < other.score
