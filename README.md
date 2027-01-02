# Awesome RAG Resources

A curated list of awesome Retrieval Augmented Generation (RAG) resources, tools, and frameworks.

## Contents

- [Frameworks & Platforms](#frameworks--platforms)
- [Agent Frameworks](#agent-frameworks)
- [Vector Stores](#vector-stores)
- [Embedding & Retrieval](#embedding--retrieval)
- [Document Processing](#document-processing)
- [Security and Privacy](#security-and-privacy)
- [Graph RAG](#graph-rag)
- [Evaluation & Benchmarks](#evaluation--benchmarks)
- [Guides & Research](#guides--research)

## Frameworks & Platforms

Production-ready frameworks and platforms for building RAG applications:

- [LangChain](https://www.langchain.com/) - Popular framework for building LLM applications with RAG capabilities
- [LlamaIndex](https://www.llamaindex.ai/) - Data framework for LLM applications with focus on RAG
- [Haystack](https://haystack.deepset.ai/) - Open-source framework for building search and RAG applications
- [Ragie](https://www.ragie.ai/) - Managed RAG platform for ingestion, indexing and retrieval
- [Kotaemon](https://github.com/Cinnamon/kotaemon) - Open-source RAG-based tool for chatting with your documents
- [RAGFlow](https://github.com/infiniflow/ragflow) - Open-source RAG engine with deep document parsing; 1.0 (Nov 2026) is a Go rewrite with an Agentic Chat mode that iterates retrieval, tool calls and evidence-sufficiency checks
- [Letta](https://www.letta.com/) - Platform for building stateful AI agents with memory capabilities
- [DSPy](https://github.com/stanfordnlp/dspy) - Framework for programming (not prompting) LM pipelines, with optimizers that tune RAG prompts and weights
- [RAG-Anything](https://github.com/HKUDS/RAG-Anything) - All-in-one multimodal RAG over text, images, tables and equations, built on LightRAG
- [PageIndex](https://github.com/VectifyAI/PageIndex) - Vectorless, reasoning-based RAG that navigates a document tree index instead of chunk similarity
- [PixelRAG](https://github.com/StarTrail-org/PixelRAG) - Apache-2.0 RAG pipeline from Berkeley Sky Computing Lab, BAIR, and Berkeley NLP (arXiv:2606.28344) that renders web pages and documents to screenshot tiles, retrieves with a LoRA-fine-tuned Qwen3-VL-Embedding, and feeds the pixels to a VLM instead of parsing them to text

## Agent Frameworks

Frameworks for building AI agents with RAG capabilities:

- [LangGraph](https://github.com/langchain-ai/langgraph) - Framework for building stateful agent workflows
- [PydanticAI](https://pydantic.dev/docs/ai/overview/) - Type-safe AI development with Pydantic
- [LlamaIndex Workflows](https://developers.llamaindex.ai/python/framework/understanding/agent/multi_agent/) - Multi-agent workflows in LlamaIndex
- [Smolagents](https://github.com/huggingface/smolagents) - Lightweight agents framework by Hugging Face
- [Microsoft Agent Framework](https://learn.microsoft.com/en-us/agent-framework/) - Multi-agent framework by Microsoft, successor to AutoGen
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1) - RL framework for training LLMs to interleave reasoning with search engine calls
- [DR Pixel](https://github.com/StarTrail-org/DRPixel) - Page-native deep research agent from the PixelRAG authors that iteratively searches and reasons over rendered page images, plus DRPixelBench (500 questions over 1.06M scientific-paper pages) (arXiv:2611.03097)

## Vector Stores

Vector databases and stores for RAG applications:

- [Qdrant](https://qdrant.tech/) - Vector database with extended filtering and performance focus
- [PostgreSQL (pgvector)](https://github.com/pgvector/pgvector) - Vector similarity search for PostgreSQL
- [Weaviate](https://weaviate.io/) - Open-source vector database
- [Chroma](https://github.com/chroma-core/chroma) - Embedded vector store for RAG applications; Chroma Cloud went read-only on December 7, 2026 and stops serving reads on December 22, 2026, while open-source Chroma stays Apache-2.0
- [Faiss](https://github.com/facebookresearch/faiss) - Efficient similarity search by Meta
- [Milvus](https://milvus.io/) - Open-source vector database for AI applications
- [Pinecone](https://www.pinecone.io/) - Managed vector database service
- [LanceDB](https://github.com/lancedb/lancedb) - Embedded, serverless vector database on the Lance columnar format with hybrid and multimodal search
- [Vespa](https://github.com/vespa-engine/vespa) - Search engine and vector database with hybrid search and multi-phase ranking at scale
- [sqlite-vec](https://github.com/asg017/sqlite-vec) - Vector search SQLite extension that runs anywhere SQLite does
- [LEANN](https://github.com/StarTrail-org/LEANN) - Low-storage vector index for local RAG that recomputes embeddings on the fly over a pruned graph instead of storing them (MLSys 2026)
- [pg_pinecone](https://github.com/pinecone-io/pg_pinecone) - Apache-2.0 Postgres extension (PostgreSQL 17/18) that indexes existing pgvector columns with an in-database engine that filters during search, with an optional switch to a Pinecone serverless index and SQL BM25/hybrid search through a Pinecone full-text index

## Embedding & Retrieval

Tools and resources for embedding generation and retrieval:

- [ColPali (Vespa)](https://vespa-engine.github.io/pyvespa/examples/simplified-retrieval-with-colpali-vlm_Vespa-cloud.html) - Simplified retrieval with ColPali and Vespa
- [ColPali (Qdrant)](https://danielvanstrien.xyz/posts/post-with-code/colpali-qdrant/2024-10-02_using_colpali_with_qdrant.html) - Using ColPali with Qdrant
- [Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval) - Anthropic's approach to contextual retrieval
- [Contextual Retrieval (Instructor)](https://python.useinstructor.com/blog/2024/09/26/implementing-anthropics-contextual-retrieval-with-async-processing/) - Implementing contextual retrieval with Instructor
- [Hugging Face Embeddings](https://huggingface.co/models?other=embeddings) - Collection of embedding models
- [Fine-tuning Embedding Models](https://www.youtube.com/watch?v=v28Pu7hsJ0s) - Guide to fine-tuning embedding models
- [Qwen3 Embedding & Reranker](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) - Apache-2.0 multilingual embedding and reranking models from 0.6B to 8B parameters
- [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) - Google's Apache-2.0 on-device multimodal embedding model (text, code, images, video, audio in one 768-dim space; load only the encoders you need, 270M–740M)
- [Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding) - Multimodal embedding and reranking models for text, image and visual-document retrieval
- [ColPali](https://github.com/illuin-tech/colpali) - Reference implementation and training code for ColPali/ColQwen visual document retrievers
- [PyLate](https://github.com/lightonai/pylate) - Library for training and serving late-interaction (ColBERT) models on Sentence Transformers
- [Sentence Transformers](https://github.com/huggingface/sentence-transformers) - Library for training and using dense, sparse and reranker embedding models
- [rerankers](https://github.com/AnswerDotAI/rerankers) - Unified API over cross-encoder, ColBERT, LLM and API rerankers
- [bm25s](https://github.com/xhluca/bm25s) - Fast pure-Python BM25 for the lexical half of hybrid search
- [FlashRetrieve](https://github.com/seanmacavaney/flash-retr) - MIT-licensed exact top-k sparse retrieval on GPUs (BM25, SPLADE) with block-max pruning and PyTerrier integration, about 39 μs per BM25 query on MS MARCO on one consumer GPU and able to search indexes larger than GPU memory (`pip install flash-retr`, arXiv:2612.04332)
- [Chonkie](https://github.com/feyninc/chonkie) - Lightweight chunking library with token, semantic, late and code chunkers
- [Evaluating Chunking Strategies](https://www.trychroma.com/research/evaluating-chunking) - Chroma's research comparing chunking strategies on retrieval quality
- [Nemotron 3.5 Embed & Rerank](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) - NVIDIA's open multimodal (text + document image) embedding models (8B, 1B) and rerankers (8B, 1B) for visual-document and agentic retrieval (OpenMDW license, arXiv:2612.02850)
- [SlideOn & mSlideOn](https://huggingface.co/collections/lightonai/slideon-and-mslideon) - LightOn's Apache-2.0 sparse retrievers (English and multilingual) for the lexical side of hybrid search, with training code
- [Cohere Rerank 5](https://cohere.com/blog/rerank-5) - Reranker that can return the relevant passages within each document in one call, with scores that support threshold filtering instead of a fixed top-k (paid)
- [pplx-embed-v2-late](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-0.6b) - Perplexity's MIT-licensed multimodal late-interaction (ColBERT-style) retrievers (0.6B, 9B) for text and visual documents, with a shared embedding space so the small model can query an index built by the large one
- [BitNet Embeddings](https://huggingface.co/microsoft/bitnet-embedding-0.6b) - Microsoft Research's MIT-licensed multilingual text embedding models (0.6B, 270M) trained natively with 1.58-bit ternary weights, 32K-token context, with optimized CPU inference through bitnet.cpp
- [Voyage rerank-3](https://blog.voyageai.com/2026/09/30/rerank-3/) - Voyage AI's rerank-3 and rerank-3-lite rerankers with 32K-token context and instruction following, aimed at long documents and code (paid)
- [pplx-embed-v2-context](https://huggingface.co/perplexity-ai/pplx-embed-v2-context-9b) - Perplexity's contextual embedding models (9B MIT-licensed, 0.6B) that embed each chunk with its whole document in view, trained by distilling graded chunk relevance instead of gold-chunk labels; the two sizes share an embedding space and also chunk page images for visual-document retrieval (arXiv:2610.38854)
- [hs-rerank-1](https://huggingface.co/hindsight-ai/hs-rerank-1) - Vectorize's MIT-licensed 114M multilingual cross-encoder reranker (fine-tuned mmBERT-small, 8,192-token pairs, eight languages including Japanese) with an int8 ONNX export for CPU serving via Text Embeddings Inference
- [KaLM-Reranker-V1-R2](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Nano-R2) - Apache-2.0 encoder-decoder rerankers (0.27B, 1B, 4B on T5Gemma 2) that cache compressed document representations, with Matryoshka pooling from 1x to 128x to trade compute for quality and 128K-token context (arXiv:2606.22807)
- [Re3Rank](https://huggingface.co/collections/Ryehr/re3rank) - Listwise reranker that scores candidates from reasoning-conditioned retrieval heads instead of verbalizing a permutation, with Apache-2.0 0.6B–8B Qwen3 and Gemma 4 weights (arXiv:2611.02550)
- [hs-embed-1](https://huggingface.co/hindsight-ai/hs-embed-1) - Vectorize's MIT-licensed 112M multilingual embedding model (eight languages including Japanese), 384-dim vectors truncatable to 64 and 8,192-token inputs, with an int8 ONNX export for CPU serving via Text Embeddings Inference; embedding sibling of hs-rerank-1
- [MetaEncoder](https://huggingface.co/facebook/meta-encoder) - Meta's 30B instruction-following multimodal bi-encoder (text, image, video) on Muse-Glimmer-30B that scores candidates for retrieval or closed-set decisions as an inner product over cacheable embeddings, so an ANN index can serve it (Apache-2.0 plus the base model's usage policy, arXiv:2610.11316); the Nov 2026 meta-encoder-v1 update ships without a license file
- [Ettin Rerankers](https://huggingface.co/blog/ettin-reranker) - Six Apache-2.0 Sentence Transformers cross-encoder rerankers (17M-1B, 8K context) on Ettin ModernBERT, with open training data and recipe
- [OpenSearch Neural Sparse asym-v1](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-asym-v1) - Learned sparse (SPLADE) retriever pairing a 41M CPU-friendly query encoder with a 137M offline document encoder, served from an inverted index
- [UIBK-Embedding-v1](https://huggingface.co/DataScience-UIBK/uibk-embedding-v1) - University of Innsbruck's Apache-2.0 179M ModernBERT retriever that packs a dense and a late-interaction (ColBERT) head into one model and one PLAID index, loading as a plain PyLate model
- [Atto](https://huggingface.co/blog/neuml/introducing-atto) - NeuML's compact dense, sparse and ColBERT embedding family from 840 params to 28M, Apache-2.0
- [OmniEVIE](https://github.com/Tencent/OmniEVIE) - Tencent's Apache-2.0 4.5B multi-vector embedding model for text, images, visual documents, video and tool retrieval that compresses each record to at most 128 int8 64-dim vectors (about 9 KB) and returns the page region or video timestamp behind each hit (arXiv:2611.32203)
- [opensearch-neural-embed-v1](https://huggingface.co/opensearch-project/opensearch-neural-embed-v1) - OpenSearch Project's first dense embedding model (Apache-2.0, 598M, 2,048-dim vectors), distilled from two teacher embedders onto Qwen3-Embedding-0.6B with no labeled data; dense sibling of the asym-v1 sparse retriever
- [FRIDA-Embeddings-V2-2B](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B) - Sber's MIT-licensed 2B English and Russian embedding model for text, code and images that emits a dense vector and late-interaction token vectors from one forward pass, with Matryoshka truncation and k-means token pooling to 32–512 vectors per document for dense, multivector or dense-then-MaxSim retrieval
- [ConTra](https://arxiv.org/abs/2611.34366) - RL-trained Qwen3.5 prefix generators (0.8B–4B) that write a short source-supported context prefix for each chunk at index time, so both embedding search and text rerankers see the document context, plus the RealContextBench contextual-retrieval benchmark; the Hugging Face weights ship without a license
- [Granite Embedding Vision R2](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2) - IBM's Apache-2.0 748M OCR-free visual document retriever that emits a 768-dim single vector and about 600 128-dim multi-vectors per page in one forward pass, for single-vector search, MaxSim search, or a single-vector shortlist reranked with the stored multi-vectors (arXiv:2611.35217)
- [Mistral Multimodal Embed (Clipstral)](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) - Mistral's Apache-2.0 1.24B dual encoder that maps native-resolution images, short video clips and multilingual text of any length into one 1,024-dim space for text-to-image and text-to-video retrieval; built for natural images and video, with documents and OCR-heavy pages out of scope (arXiv:2611.40240)
- [Yuanbao-Reranker](https://github.com/Yuanbao-Search/Yuanbao-Reranker) - Tencent's Apache-2.0 Qwen3-based pointwise text rerankers (0.6B, 4B, 8B, up to 8,192-token inputs) for Chinese, multilingual, English, long-document and code retrieval, plus pruned v1.5 checkpoints (0.4B, 2.4B) with about 31–41% fewer parameters (arXiv:2612.01429)
- [SPECTER3](https://huggingface.co/blog/allenai/specter3) - Ai2's Apache-2.0 embedding models for scientific paper and patent retrieval (small 270M, base 0.6B, large 4B, plus a late-interaction 0.6B), instruction-following with 32K-token full-paper context, released with the SPECTER-Bench retrieval suite; successor to SPECTER2
- [WeMM-Embedding-Omni](https://github.com/Tencent/WeMM-Embedding) - Tencent WeChat Vision's Apache-2.0 omnimodal embedding models (0.9B, 3B, 5B, 9B, 35B-A3B MoE) that map text, images, visual documents, audio, and video with its soundtrack into one Matryoshka-truncatable vector space, with Sentence Transformers support, vLLM/SGLang serving, and FP8/GGUF builds (arXiv:2612.15097)
- [Luxical-Two](https://huggingface.co/DatologyAI/luxical-two) - DatologyAI's Apache-2.0 lexical-dense embedding model for fast CPU-only full-document embedding (256-dim) across 150+ languages, source code, and technical text, built on the open luxical 2.0 package (arXiv:2612.17639)
- [Param 2 Embedding 1B](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B) - BharatGen's Apache-2.0 1.4B multilingual embedding model for cross-lingual retrieval across English and all 22 scheduled Indian languages, with vLLM serving (gated download on Hugging Face)
- [OpenEmbed](https://github.com/UCSC-VLAA/OpenEmbed) - UC Santa Cruz's fully open multimodal embedding models (0.8B, 2B, 4B, 9B on Qwen3.5) that put text, images, document pages and image-text pairs in one space, released with the 51M-pair training data, cached teacher embeddings and per-model recipes (Apache-2.0 code, CC BY-NC 4.0 weights, arXiv:2612.02432)
- [LEAN](https://github.com/dltmddbs100/LEAN) - MIT-licensed extractive context compressor for RAG (ModernBERT base and large checkpoints) that makes a keep/drop call for every retrieved sentence in one encoder pass, trained with RL on a frozen reader's answers to balance answer quality, compression rate and latency (AAAI 2027, arXiv:2612.03679)
- [jina-embeddings-v5.1-omni](https://huggingface.co/jinaai/jina-embeddings-v5.1-omni-small) - Jina AI's multimodal embedding models (nano 0.95B, small 1.56B) mapping text, images, visual documents, audio and video into one vector space, with task adapters, GGUF/MLX builds and retrieval text vectors compatible with jina-embeddings-v5-text (CC BY-NC 4.0)
- [Alambic](https://huggingface.co/gwenlake/alambic-l) - Gwenlake's Apache-2.0 biomedical and clinical cross-encoder rerankers (Alambic-S 68M, Alambic-M 120M, Alambic-L 310M) distilled from Qwen3-Reranker-4B for CPU-only on-site deployment, 8,192-token context and Sentence Transformers CrossEncoder support (arXiv:2612.26959)
- [FastEmbed](https://github.com/qdrant/fastembed) - Qdrant's Apache-2.0 lightweight Python library for fast CPU and GPU embedding generation (dense, sparse/BM25, ColBERT late-interaction, image and cross-encoder rerankers) on ONNX Runtime without PyTorch
- [Racine](https://huggingface.co/collections/Linkup-Platform/racine) - Linkup's Apache-2.0 English dense, late-interaction and sparse retrievers at 17M and 150M parameters, built on encoders pretrained from scratch with BM25-style text normalization (arXiv:2612.31336)
- [blink](https://huggingface.co/collections/minishlab/blink) - MinishLab's MIT-licensed static embedding models (blink-8M English, blink-multilingual-64M, blink-code-16M) for fast CPU retrieval (arXiv:2612.40504)
- [EmbeddingGemma for Biomedicine](https://developers.google.com/health-ai-developer-foundations/embeddinggemma-biomed/model-card) - Google DeepMind's open-weight biomedical embedding model mapping medical images, clinical text and single-cell profiles into one 768-dim space (270M–740M), under the Health AI Developer Foundations terms of use
- [OpenSearch Neural Sparse asym-multilingual-v1](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-asym-multilingual-v1) - Apache-2.0 multilingual learned sparse retriever pairing a 124M CPU query encoder with a 330M offline document encoder, using readable English WordPiece sparse vectors across 18 languages

## Document Processing

Tools for processing and parsing documents:

- [LlamaParse](https://www.llamaindex.ai/llamaparse) - Document parsing tool by LlamaIndex
- [LlamaParse Documentation](https://developers.llamaindex.ai/llamaparse/parse/getting_started/) - Official documentation for LlamaParse document parsing
- [Docling](https://github.com/docling-project/docling) - Document understanding toolkit
- [Markitdown](https://github.com/microsoft/markitdown) - Document processing framework by Microsoft
- [MinerU](https://github.com/opendatalab/MinerU) - PDF and Office-to-Markdown/JSON parser with layout, table, formula and OCR support
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) - OCR and document parsing toolkit including the compact PaddleOCR-VL model
- [Marker](https://github.com/datalab-to/marker) - Fast PDF/EPUB/Office to Markdown and JSON conversion with optional LLM assist (GPL code, restricted model weights)
- [olmOCR](https://github.com/allenai/olmocr) - Ai2's VLM-based toolkit for linearizing PDFs into clean text at scale
- [LiteParse](https://github.com/run-llama/liteparse) - Fast local PDF parser with bounding boxes, no LLM or cloud required; the optional OCRia-nano-1 backend (8.1M-parameter OCR and table/layout models on CPU or WebAssembly) has its own revenue-capped model license while LiteParse stays Apache-2.0
- [Nemotron 3.5 Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse) - NVIDIA's open 631M-parameter document extraction model for text, tables and charts (OpenMDW license)

## Security and Privacy

Resources for securing RAG applications:

- [OpenFGA with LangChain](https://auth0.com/blog/building-a-secure-rag-with-python-langchain-and-openfga/#Proposed-Solution--Secure-Retrieval-with-LangChain--OpenAI--and-OpenFGA) - Build a secure RAG agent using LangChain and Auth0 FGA on Node.js
- [Secure RAG with LlamaIndex](https://developer.auth0.com/resources/labs/authorization/building-rag-apps-with-llamaindex-and-fga#overview) - Authorization in RAG applications
- [Qdrant Security](https://qdrant.tech/documentation/security/) - API keys and JWT-based role-based access control in Qdrant
- [LlamaIndex and LLMGuard](https://www.llamaindex.ai/blog/secure-rag-with-llamaindex-and-llm-guard-by-protect-ai) - Secure RAG implementation with LLMGuard
- [LangSmith User Management](https://docs.langchain.com/langsmith/user-management) - User management and access control in LangSmith
- [OWASP LLM08: Vector and Embedding Weaknesses](https://genai.owasp.org/llmrisk/llm082025-vector-and-embedding-weaknesses/) - OWASP Top 10 for LLMs entry on RAG-specific risks and mitigations

## Graph RAG

Knowledge-graph and structure-aware retrieval approaches:

- [GraphRAG](https://github.com/microsoft/graphrag) - Microsoft's modular graph-based RAG pipeline with community summaries
- [LightRAG](https://github.com/HKUDS/LightRAG) - Simple, fast graph-based RAG with dual-level retrieval and incremental updates
- [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) - Memory-inspired graph RAG for multi-hop retrieval with cheap indexing
- [Neo4j GraphRAG for Python](https://github.com/neo4j/neo4j-graphrag-python) - Official Neo4j package for building knowledge graphs and graph retrievers
- [GraphRAG-Bench](https://github.com/GraphRAG-Bench/GraphRAG-Benchmark) - Benchmark and analysis of when graph structure actually helps RAG (ICLR'26)
- [Relate](https://github.com/relatedb/relate) - Neo4j's Apache-2.0 embedded, in-process graph database in Rust (openCypher, in-memory or WAL-backed on disk) where one Cypher query can combine vector similarity search with graph traversal, with an MCP server and CLI for agents
- [GraphRAG Toolkit](https://github.com/awslabs/graphrag-toolkit) - Apache-2.0 Python toolkit from AWS Labs that builds a hierarchical lexical graph (source, chunk, topic, statement, fact, entity) for traversal-based retrieval, plus BYOKG-RAG for existing knowledge graphs; runs on Neo4j or FalkorDB with pgvector or OpenSearch
- [PocketGraph](https://github.com/senemashak/pocketgraph) - Stanford, Amazon, and Tel Aviv University's just-in-time GraphRAG (arXiv:2612.31845) that builds a lean knowledge graph on the fly from the query stream instead of upfront, storing at least 71% fewer relations than standard graph construction and cutting total tokens by up to 23% versus standard RAG

## Evaluation & Benchmarks

Tools and benchmarks for measuring retrieval and RAG quality:

- [Ragas](https://github.com/vibrantlabsai/ragas) - Metrics and synthetic test-set generation for evaluating RAG pipelines
- [DeepEval](https://github.com/confident-ai/deepeval) - Pytest-style LLM and RAG evaluation for CI regression gates
- [Phoenix](https://github.com/Arize-ai/phoenix) - OpenTelemetry-based tracing and evaluation for LLM and retrieval pipelines (ELv2)
- [TruLens](https://github.com/truera/trulens) - Feedback-function evaluation and tracing for RAG apps (RAG triad)
- [MTEB](https://github.com/embeddings-benchmark/mteb) - Massive Text Embedding Benchmark and leaderboard for choosing embedding models
- [ViDoRe V3](https://arxiv.org/abs/2601.08620) - Benchmark for visual document retrieval and RAG in enterprise scenarios
- [CoRA-Bench](https://github.com/ZettaQuant/cora-bench) - Apache-2.0 benchmark (Stanford, Georgia Tech, ZettaQuant; NeurIPS 2026 Long-Context FM workshop, arXiv:2611.10238) of how well context selectors (truncation, BM25, dense, dense + rerank, LLMLingua-2, Provence) preserve evidence under shared 32K–128K token budgets on BABILong, LOONG, NoLiMa and LongMemEval; rankings flip between evidence recall and answer accuracy
- [ParseBench](https://github.com/run-llama/ParseBench) - Apache-2.0 document-parsing benchmark for agent pipelines (arXiv:2604.08538) scoring tables, charts, faithfulness, formatting, visual grounding and forms with rule-based tests; ParseBench 2 adds severity-aware scoring over 4,317 pages
- [AutoRAGBench](https://github.com/ZhanGHanG9991/AutoRAGBench) - Benchmark of LLM agents building RAG systems from scratch across nine tasks (arXiv:2611.25582)
- [Are We Done with Multi-Hop RAG?](https://arxiv.org/abs/2612.35738) - Microsoft audit (ECIR 2027) of the five QA benchmarks used to evaluate HippoRAG 2 and later multi-hop RAG systems: with the reader fixed and only the evidence varied, the strongest pipeline beats dense retrieval by at most 3.5 F1 on three of them, HippoRAG 2 is indistinguishable from its own dense retriever, and real headroom remains only on serial chains with unnamed hops
- [ProvGauge](https://github.com/ProvSight/ProvGauge) - Apache-2.0 tool for auditing RAG and agent-memory evaluations on your own data: checks whether questions need retrieval, reviews graders and answer keys, and compares against flat retrieval at equal token budgets (arXiv:2612.43880)

## Guides & Research

Essays, research, and reference architectures on building RAG systems:

- [Effective Context Engineering for AI Agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) - Anthropic's guide to curating what goes into an agent's context window
- [Context Rot](https://www.trychroma.com/research/context-rot) - Chroma's research on how LLM performance degrades as input length grows
- [How We Built Our Multi-Agent Research System](https://www.anthropic.com/research/multi-agent-research-system) - Anthropic's engineering write-up on agentic search and research
- [Retrieval Augmented Generation Compositionality](https://arxiv.org/abs/2610.29722) - IBM and Weizmann study of 450 RAG pipeline configurations where techniques that help alone do not add up when combined (three retrieval techniques predicted +47% NDCG@10 together and delivered +17%), with the Apache-2.0 lasagna framework
- [Memory Tax: Dissecting the Net Value of Agent Memory](https://arxiv.org/abs/2610.34073) - UIUC, Tsinghua, and others (Oct 2026) find that on LongMemEval-s, PersonaMem-v2, and MINT-Eval, many of the 11 agent memory systems evaluated underperform a naive hybrid RAG baseline (BM25, dense retrieval, and a reranker over raw conversation history) in many settings, at substantially higher cost, and analyze that tax along faithfulness, accessibility, and robustness
- [Context as Infrastructure: Knowledge Compilation for Retrieval](https://arxiv.org/abs/2610.41172) - InfiniFlow and ECNU paper behind RAGFlow's compilation pipeline: an agentic harness with only BM25 and grep reaches 91% on FRAMES with no vector index, compiled structure adds no measurable accuracy, and claim-evidence navigation trees cut query tokens by 38% on average
- [Retriever-Free Retrieval: Navigating Documents with Decision Models](https://arxiv.org/abs/2610.35868) - Cornell and ASAPP's DecisionRAG navigates a corpus's topic, document, and passage hierarchy with single-forward-pass decision-model judgments instead of a first-stage retriever, beating dense retrieval plus an 8B reranker by 13.8 R@1 on MultiDoc2Dial at 0.7–1.8 s per query
- [e-means: Outperforming k-means in One-Tenth the Epochs](https://arxiv.org/abs/2611.09501) - Meta FAIR's mini-batch k-means with EMA centroid updates and scaling-law defaults (no hyperparameter sweep) that beats Lloyd's 25-epoch loss in 1.4–2.6 epochs (10–45x GPU speedup), which speeds up training IVF partitions for vector indexes; shipped in Faiss 1.16.0
- [Big Graphs, Small Vectors: HNSW at a Billion](https://hornet.dev/blog/big-graphs-small-vectors-hnsw-at-a-billion) - How HNSW query cost and recall hold up at 1B vectors with 2-bit quantization and disk rescoring
- [Agentic Systems Need Multi-Run Evaluation](https://arxiv.org/abs/2611.31266) - Study of a deployed agentic RAG system over product documentation (739 questions, ten runs each) where the retrieval hit rate falls from 69.4% in any run to 50.9% in every run and retrieval causes 43.9% of run-to-run divergence, arguing that agentic RAG needs multi-run evaluation (NeurIPS 2026 AABA4ET workshop)
- [BRAG: Bayesian Retrieval Augmented Generation](https://arxiv.org/abs/2611.31656) - Apple paper that models each chunk's query distribution and drifting utility so retrieval learns online from curator feedback, recovering Rocchio-style feedback, query averaging and NUDGE as special cases; when a newer chunk makes an old one obsolete it retrieves the new chunk 0.80–0.86 of the time while plain search and those methods stay at Recall@5 0.67–0.71
- [Quantize, Repair, Check: How Far LLM Embedders and Rerankers Can Go Below 16 Bits](https://arxiv.org/abs/2612.39298) - Study of sixteen LLM embedders and rerankers at llama.cpp GGUF levels, testing how far they can go while staying within ±0.01 nDCG@10 of 16 bits, with imatrix repair and a label-free top-10 overlap check that predicts whether a level fails (MIT code at https://github.com/wendli01/p2026-retrieval-quant)
- [Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention](https://arxiv.org/abs/2612.44477) - Columbia, IBM, and NYU paper on trainable sparse cross-attention layers that retrieve from an external text bank during decoding instead of prefilling retrieved passages into the context, with public code and checkpoints
