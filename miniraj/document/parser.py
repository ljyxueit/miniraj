import os
import tempfile
from typing import List
from miniraj.document.schema import Document, Chunk, ImageRef


class PDFParser:
     """Parse PDF documents — extract text and images.
     
     Inspired by UltraRAG's corpus/mineru_parse + build_mineru_corpus.
     Uses pdfplumber for text and pypdfium2 for page-to-image rendering.
     """

     def __init__(self, image_output_dir: str = None):
         self.image_output_dir = image_output_dir or tempfile.mkdtemp(prefix="miniraj_images_")
         os.makedirs(self.image_output_dir, exist_ok=True)

     def parse(self, pdf_path: str) -> Document:
         doc = Document(source_path=pdf_path)
         doc.metadata["image_dir"] = self.image_output_dir
         self._extract_text(pdf_path, doc)
         self._extract_images(pdf_path, doc)
         return doc

     def _extract_text(self, pdf_path: str, doc: Document):
         import pdfplumber
         page_map = {}
         with pdfplumber.open(pdf_path) as pdf:
             doc.metadata["total_pages"] = len(pdf.pages)
             for i, page in enumerate(pdf.pages):
                 text = page.extract_text() or ""
                 tables = page.extract_tables()
                 if tables:
                     for table in tables:
                         table_text = self._table_to_text(table)
                         if table_text:
                             text += "\n[TABLE]\n" + table_text + "\n[/TABLE]"
                 page_map[i + 1] = text
         doc.metadata["page_map"] = page_map

     def _table_to_text(self, table: List) -> str:
         rows = []
         for row in table:
             cleaned = [str(cell).strip() if cell else "" for cell in row]
             rows.append(" | ".join(cleaned))
         return "\n".join(rows)

     def _extract_images(self, pdf_path: str, doc: Document):
         import pypdfium2 as pdfium
         pdf = pdfium.PdfDocument(pdf_path)
         base_name = os.path.splitext(os.path.basename(pdf_path))[0]
         for i in range(len(pdf)):
             page = pdf[i]
             bitmap = page.render(scale=2)
             pil_image = bitmap.to_pil()
             img_path = os.path.join(self.image_output_dir, f"{base_name}_page_{i+1}.png")
             pil_image.save(img_path, "PNG")
             doc.images.append(ImageRef(
                 path=img_path,
                 page_num=i + 1,
                 caption=f"Page {i+1} of {base_name}",
             ))
         pdf.close()

     def build_chunks(self, doc: Document, chunker) -> List[Chunk]:
         page_map = doc.metadata.get("page_map", {})
         chunks = []
         for page_num, text in sorted(page_map.items()):
             page_chunks = chunker.chunk_text(text, doc.source_path, page_num)
             chunks.extend(page_chunks)
         doc.chunks = chunks
         return chunks

     def cleanup(self):
         import shutil
         if os.path.exists(self.image_output_dir):
             shutil.rmtree(self.image_output_dir, ignore_errors=True)
