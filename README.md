# Arabic Legal RAG — Egyptian VAT Law

An Arabic Retrieval-Augmented Generation (RAG) system built around Egypt's Value Added Tax Law No. 67 of 2016.

The project retrieves relevant legal provisions from a structured Arabic legal corpus, combines dense and sparse retrieval, and generates source-grounded answers using a hosted LLM.

## Features

- Arabic legal document processing and segmentation.
- Chunking that preserves article and provision structure.
- Multilingual embeddings using `intfloat/multilingual-e5-base`.
- Dense retrieval with Qdrant.
- Sparse retrieval using BM25.
- Hybrid ranking using Reciprocal Rank Fusion (RRF).
- LLM-based answer generation through Groq API.
- Source references for retrieved legal provisions.
- Abstention when the available legal text does not support an answer.
- Direct source-text output for exhaustive exemption-list questions.

## Architecture

```text
Legal Documents (PDF / TXT)
          |
          v
Text Extraction & Cleaning
          |
          v
Segmentation & Chunking
          |
          v
Multilingual Embeddings
          |
          v
     Qdrant Index
          |
          +-------------------+
          |                   |
          v                   v
     Dense Search          BM25 Search
          |                   |
          +---------+---------+
                    |
                    v
             RRF Hybrid Ranking
                    |
                    v
              Retrieved Chunks
                    |
                    v
             Groq LLM Generation
                    |
                    v
        Answer with Legal Sources
