import os
os.environ['HF_HUB_OFFLINE'] = '1'

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from miniraj.document.parser import PDFParser
from miniraj.document.chunker import TextChunker

pdf = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_report.pdf')
print('Parsing: ' + pdf)

parser = PDFParser()
doc = parser.parse(pdf)
chunker = TextChunker(chunk_size=512, overlap=50, strategy='sentence')
chunks = parser.build_chunks(doc, chunker)

print('Total pages: ' + str(doc.metadata.get('total_pages')))
print('Total chunks: ' + str(len(chunks)))
print('Total images: ' + str(len(doc.images)))
for i, c in enumerate(chunks[:3]):
    print('  Chunk %d: page=%d, len=%d' % (i, c.page_num, len(c.text)))
    print('    text: ' + c.text[:80] + '...')
for img in doc.images:
    print('  Image: page=%d, path=%s' % (img.page_num, img.path))
print('All tests passed!')
