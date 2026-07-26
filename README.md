# MiniRAG

A lightweight RAG (Retrieval-Augmented Generation) engine inspired by the architecture of **UltraRAG 2.1** and **MCP (Model Context Protocol)**.

Built for learning and experimentation — not YAML pipelines, just clean Python code.

## Architecture

`
User Query
    |
    v
[PDFParser] --> text + images
    |
    v
[TextChunker] --> sentence/token/recursive chunks
    |
    v
[DenseRetriever]         [BM25Retriever]
  (BGE-small-zh + FAISS)   (jieba + BM25Okapi)
    |                          |
    +-------> [HybridRetriever] <----+
                   |
              (RRF Fusion)
                   |
                   v
              [Reranker]
         (Cross-Encoder optional)
                   |
                   v
              [TextGenerator] / [MultimodalGenerator]
                   |
                   v
                Answer
`

## Quick Start

`ash
# Install dependencies
pip install -r requirements.txt

# Run vanilla RAG demo
python examples/demo_vanilla.py

# Run multimodal RAG demo
python examples/demo_multimodal.py
`

## Components

| Module | Description |
|--------|-------------|
| document.parser | PDF parsing: text extraction (pdfplumber) + page-to-image (pypdfium2) |
| document.chunker | Text chunking: sentence / token / recursive strategies |
| etrieval.dense | Dense vector search with SentenceTransformers + FAISS |
| etrieval.sparse | BM25 sparse search with jieba Chinese tokenization |
| etrieval.hybrid | Hybrid search with Reciprocal Rank Fusion (RRF) |
| etrieval.reranker | Cross-encoder re-ranking (BGE-reranker, fallback-safe) |
| generation.text_gen | Text generation (HuggingFace / Ollama / mock) |
| generation.multimodal_gen | Multimodal generation with Qwen-VL (image + text) |

## Models Used

- **Dense embedding**: [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)
- **Reranker**: [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- **Multimodal VLM**: [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)

All models are downloaded on first use and cached locally.

## References

- [UltraRAG](https://github.com/OpenBMB/UltraRAG) - The original framework that inspired this project
- [MCP (Model Context Protocol)](https://modelcontextprotocol.io/) - Standard for modular AI components
