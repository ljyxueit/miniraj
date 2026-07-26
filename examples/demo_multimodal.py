import os
os.environ['HF_HUB_OFFLINE'] = '1'

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from miniraj.core.context import RAGContext
from miniraj.core.pipeline import Pipeline
from miniraj.document.parser import PDFParser
from miniraj.document.chunker import TextChunker
from miniraj.retrieval.dense import DenseRetriever
from miniraj.retrieval.sparse import BM25Retriever
from miniraj.retrieval.hybrid import HybridRetriever
from miniraj.retrieval.reranker import Reranker
from miniraj.generation.multimodal_gen import MultimodalGenerator

PDF_PATH = 'data/sample_report.pdf'


def step_parse_pdf(ctx):
    parser = PDFParser()
    doc = parser.parse(PDF_PATH)
    chunker = TextChunker(chunk_size=512, overlap=50, strategy='sentence')
    parser.build_chunks(doc, chunker)
    ctx.documents = [doc]
    ctx.chunks = doc.chunks
    ctx.images = doc.images
    print('    %d chunks, %d images' % (len(doc.chunks), len(doc.images)))
    for img in doc.images:
        print('      Image page %d: %s' % (img.page_num, os.path.basename(img.path)))
    ctx._parser = parser
    return ctx


def step_build_indexes(ctx):
    dense = DenseRetriever(model_name='BAAI/bge-small-zh-v1.5')
    dense.build_index(ctx.chunks)
    sparse = BM25Retriever(lang='zh')
    sparse.build_index(ctx.chunks)
    ctx._dense = dense
    ctx._sparse = sparse
    return ctx


def step_hybrid_search(ctx):
    hybrid = HybridRetriever(dense=ctx._dense, sparse=ctx._sparse, rrf_k=60.0)
    results = hybrid.search_separate(ctx.query, top_k=5)
    ctx.dense_results = results['dense']
    ctx.sparse_results = results['sparse']
    ctx.fused_results = results['fused']

    page_images = {img.page_num: img.path for img in ctx.images}
    for r in ctx.fused_results:
        if r.page_num in page_images:
            r.image_paths.append(page_images[r.page_num])

    r0 = results['fused'][0]
    print('    Dense top1: %.4f' % results['dense'][0].score)
    print('    BM25 top1:  %.4f' % results['sparse'][0].score)
    print('    Fused top1: %.4f (page %d)' % (r0.score, r0.page_num))
    return ctx


def step_rerank(ctx):
    reranker = Reranker(model_name='BAAI/bge-reranker-v2-m3')
    ctx.reranked_results = reranker.rerank(ctx.query, ctx.fused_results, top_k=3)
    print('    Reranked top1 score: %.4f' % ctx.reranked_results[0].score)
    return ctx


def step_multimodal_generate(ctx):
    generator = MultimodalGenerator(
        model_name='Qwen/Qwen2.5-VL-7B-Instruct',
        max_images=3,
    )
    ctx.answer = generator.generate(ctx.query, ctx.reranked_results)
    print('    Answer: %s' % ctx.answer[:300])
    return ctx


def main():
    ctx = RAGContext()
    ctx.query = '\u62a5\u544a\u4e2d\u7684\u56fe\u8868\u5c55\u793a\u4e86\u4ec0\u4e48\u4fe1\u606f\uff1f\u8bf7\u7ed3\u5408\u56fe\u7247\u5185\u5bb9\u56de\u7b54\u3002'

    pipeline = Pipeline(name='MiniRAG Multimodal RAG')
    (pipeline
     .add_step('ParsePDF', step_parse_pdf)
     .add_step('BuildIndexes', step_build_indexes)
     .add_step('HybridSearch', step_hybrid_search)
     .add_step('Rerank', step_rerank)
     .add_step('MultimodalGen', step_multimodal_generate)
     .run(ctx))


if __name__ == '__main__':
    main()
