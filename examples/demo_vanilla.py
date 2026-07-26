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
from miniraj.generation.text_gen import TextGenerator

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
    return ctx


def step_build_dense(ctx):
    dense = DenseRetriever(model_name='BAAI/bge-small-zh-v1.5')
    dense.build_index(ctx.chunks)
    ctx._dense = dense
    return ctx


def step_build_bm25(ctx):
    sparse = BM25Retriever(lang='zh')
    sparse.build_index(ctx.chunks)
    ctx._sparse = sparse
    return ctx


def step_hybrid_search(ctx):
    hybrid = HybridRetriever(dense=ctx._dense, sparse=ctx._sparse, rrf_k=60.0)
    results = hybrid.search_separate(ctx.query, top_k=5)
    ctx.dense_results = results['dense']
    ctx.sparse_results = results['sparse']
    ctx.fused_results = results['fused']
    r0 = results['dense'][0]
    r1 = results['sparse'][0]
    r2 = results['fused'][0]
    print('    Dense top1: %.4f  %s' % (r0.score, r0.text[:60]))
    print('    BM25 top1:  %.4f  %s' % (r1.score, r1.text[:60]))
    print('    Fused top1: %.4f  %s' % (r2.score, r2.text[:60]))
    return ctx


def step_rerank(ctx):
    reranker = Reranker(model_name='BAAI/bge-reranker-v2-m3')
    ctx.reranked_results = reranker.rerank(ctx.query, ctx.fused_results, top_k=3)
    r0 = ctx.reranked_results[0]
    print('    Reranked top1: %.4f  %s' % (r0.score, r0.text[:60]))
    return ctx


def step_generate(ctx):
    generator = TextGenerator(backend='echo')
    ctx.answer = generator.generate(ctx.query, ctx.reranked_results)
    print('    Answer: %s' % ctx.answer[:200])
    return ctx


def main():
    ctx = RAGContext()
    ctx.query = '\u8fd9\u4efd\u62a5\u544a\u4e3b\u8981\u8ba8\u8bba\u4e86\u4ec0\u4e48\u5185\u5bb9\uff1f'

    pipeline = Pipeline(name='MiniRAG Vanilla RAG')
    (pipeline
     .add_step('ParsePDF', step_parse_pdf)
     .add_step('BuildDenseIndex', step_build_dense)
     .add_step('BuildBM25Index', step_build_bm25)
     .add_step('HybridSearch', step_hybrid_search)
     .add_step('Rerank', step_rerank)
     .add_step('Generate', step_generate)
     .run(ctx))


if __name__ == '__main__':
    main()
