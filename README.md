# Agentic CRAG

**Agentic Framework for Corrective RAG: Integrating Small Language Models for Dynamic Evaluation and Context Filtering**

Agentic CRAG is a research-oriented Retrieval-Augmented Generation (RAG) framework designed to improve answer reliability through intelligent retrieval, evidence evaluation, and corrective processing.

The system uses a six-node LangGraph workflow with hybrid semantic and BM25 retrieval, MiniLM-based reranking, and a local Qwen2.5-3B-Instruct model for relevance grading and context filtering. Groq-hosted GPT-OSS-20B supports answer generation and verification, while conditional web fallback handles insufficient local evidence.

The project includes a benchmark suite of 100 queries for comparing the proposed Agentic CRAG approach with conventional Linear RAG in terms of answer correctness, hallucination control, context relevance, and execution latency.

**Technologies:** Python, LangGraph, ChromaDB, Qwen2.5-3B, Sentence Transformers, BM25, Groq API, and Streamlit.
