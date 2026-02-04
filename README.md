# Phase 3 RAG System

Advanced Retrieval-Augmented Generation (RAG) system with **Query Intelligence** (Query Rewriter + HyDE), hybrid retrieval, cross-encoder reranking, and context compression.

## Overview

This is a production-ready, multi-phase RAG system built with FastAPI that enables semantic search and question-answering over document collections. Phase 3 introduces **query intelligence** to handle vague or poorly-formed user queries by rewriting them and optionally using HyDE (Hypothetical Document Embeddings) for improved retrieval accuracy.

### Key Features

**Phase 3 Features (NEW):**
- **Query Rewriter**: Transforms vague queries into clearer, more specific search queries using LLM
- **HyDE (Hypothetical Document Embeddings)**: Generates a hypothetical answer and searches using its embedding for better semantic matching

**Phase 2 Features:**
- **Hybrid Retrieval**: Combines dense (semantic) and sparse (keyword-based) search
- **Cross-Encoder Reranking**: Re-scores retrieved documents for accuracy
- **Context Compression**: Removes duplicate and redundant information

**Phase 1 Features:**
- **Multi-Format Support**: Ingests PDF, DOCX, TXT, and Markdown files
- **Vector Database**: Uses Qdrant Cloud for scalable vector storage
- **Configurable Pipeline**: Toggle all features via environment variables

## Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Application                     │
│                         (main.py)                            │
└────────────┬────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────┐
│                      RAG Pipeline                            │
│                    (rag_pipeline.py)                         │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐  │
│  │   Ingestion  │  │ Query Intel  │  │   Retrieval     │  │
│  │              │  │ (Phase 3)    │  │   (Phase 2)     │  │
│  └──────────────┘  └──────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────┐
│                     Core Components                          │
│                      (rag_core.py)                           │
│                                                              │
│  ┌────────────── PHASE 3 ──────────────┐                   │
│  │  QueryRewriter    │  HyDEGenerator  │                   │
│  │  (LangChain)      │  (LangChain)    │                   │
│  └─────────────────────────────────────┘                   │
│                                                              │
│  ┌────────────── PHASE 2 ──────────────┐                   │
│  │  BM25Retriever    │  HybridRetriever│                   │
│  │  CrossEncoderRR   │  ContextCompress│                   │
│  └─────────────────────────────────────┘                   │
│                                                              │
│  ┌────────────── PHASE 1 ──────────────┐                   │
│  │  EmbeddingEncoder │  QdrantVectorDB │                   │
│  │  DocumentChunker  │  HFSpaceLLM     │                   │
│  └─────────────────────────────────────┘                   │
└─────────────────────────────────────────────────────────────┘
```

### Phase 3 Query Flow (Complete Pipeline)

```
User Query: "What does it do?"
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ PHASE 3: QUERY INTELLIGENCE                          │
└──────────────────────────────────────────────────────┘
    │
    ├─► QueryRewriter.rewrite()
    │   ├─ Checks if query is clear (>5 words + "?")
    │   ├─ If vague: Uses LLM to rewrite
    │   │  Prompt: "Rewrite this query to be more specific..."
    │   │  Original: "What does it do?"
    │   │  Rewritten: "What are the main features and functionalities?"
    │   └─ Returns rewritten query
    │
    ▼
Rewritten Query: "What are the main features and functionalities?"
    │
    ├─► IF HyDE is enabled:
    │   │
    │   └─► HyDEGenerator.get_hyde_embedding()
    │       ├─ generate_hypothetical_doc()
    │       │  Prompt: "Generate a detailed answer to this question..."
    │       │  Generated: "The system offers three main features:
    │       │             1) Document ingestion with PDF/DOCX support
    │       │             2) Semantic search using embeddings
    │       │             3) AI-powered question answering..."
    │       │
    │       ├─ EmbeddingEncoder.encode(hypothetical_doc)
    │       └─ Returns HyDE embedding
    │       
    │       ┌─────────────────────────────────────┐
    │       │ Vector Search with HyDE Embedding   │
    │       │ (Dense search only, top-20)         │
    │       └─────────────────────────────────────┘
    │               │
    │               ├─► Reranking (if enabled)
    │               └─► Compression (if enabled)
    │
    └─► ELSE (Normal retrieval):
        │
        ▼
┌──────────────────────────────────────────────────────┐
│ PHASE 2: HYBRID RETRIEVAL                            │
└──────────────────────────────────────────────────────┘
        │
        ├─► Dense Search (Qdrant, top-20)
        │   └─ Encode rewritten query → Vector search
        │
        ├─► Sparse Search (BM25, top-20)
        │   └─ Keyword matching on rewritten query
        │
        ├─► Fusion (weighted combination)
        │   └─ fusion_score = 0.7*dense + 0.3*sparse
        │
        ├─► Reranking (CrossEncoder, top-10)
        │   └─ Re-score with ms-marco-MiniLM-L-6-v2
        │
        └─► Compression (top-5)
            ├─ Deduplication (removes exact duplicates)
            └─ Redundancy removal (removes >85% similar)
        │
        ▼
Final 5 Contexts
        │
        ▼
┌──────────────────────────────────────────────────────┐
│ PHASE 1: ANSWER GENERATION                           │
└──────────────────────────────────────────────────────┘
        │
        ├─► RAGPrompts.format_contexts()
        ├─► RAGPrompts.get_qa_prompt()
        └─► HFSpaceLLMClient.generate()
        │
        ▼
Answer + Contexts + Metadata
```

### Document Ingestion Flow (Unchanged from Phase 2)

```
Upload File (PDF/DOCX/TXT/MD)
    │
    ▼
DocumentLoader.load_file()
    │ (Extracts text from file)
    ▼
DocumentChunker.chunk_document()
    │ (512-token chunks, 50-token overlap)
    ▼
EmbeddingEncoder.encode_batch()
    │ (384-dim embeddings, all-MiniLM-L6-v2)
    ▼
QdrantVectorDB.upsert_documents()
    │ (COSINE distance, HNSW indexing)
    ▼
BM25Retriever.index_documents()
    │ (Builds in-memory BM25 index)
    ▼
Success Response
```

## Tech Stack

### Core Framework
- **FastAPI** (0.104.1): Modern async web framework
- **Uvicorn** (0.24.0): ASGI server
- **Pydantic** (2.5.0): Data validation

### Machine Learning & NLP
- **sentence-transformers** (2.3.1): Embeddings and reranking
  - Embedding: `all-MiniLM-L6-v2` (384-dim)
  - Reranker: `ms-marco-MiniLM-L-6-v2`
- **transformers** (4.36.0): HuggingFace models
- **torch** (2.2.0): PyTorch backend
- **rank-bm25** (0.2.2): BM25 sparse retrieval
- **scikit-learn** (1.3.2): Cosine similarity

### Document Processing
- **langchain-core** (0.1.10) & **langchain** (0.1.0): 
  - `PromptTemplate` for query rewriting and HyDE
  - `RecursiveCharacterTextSplitter` for chunking
- **PyPDF2** (3.0.1): PDF extraction
- **docx2txt** (0.8): DOCX extraction

### Vector Database
- **qdrant-client** (1.7.0): Qdrant Cloud client

### Utilities
- **requests** (2.31.0): LLM API calls
- **python-dotenv** (1.0.0): Environment management
- **python-multipart** (0.0.6): File uploads

## Installation & Setup

### Prerequisites
- Python 3.8+
- Qdrant Cloud account (or local Qdrant)
- HuggingFace Space with LLM endpoint

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables

Create a `.env` file:

```env
# Qdrant Configuration
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION_NAME=documents

# HuggingFace Space Configuration
HF_SPACE_URL=https://your-space.hf.space
HF_SPACE_ENDPOINT=/generate
HF_TOKEN=your_hf_token  # Optional

# Document Processing
CHUNK_SIZE=512
CHUNK_OVERLAP=50
TOP_K=5

# ============ PHASE 3 FEATURES ============
# Query Intelligence
ENABLE_QUERY_REWRITING=True
ENABLE_HYDE=False  # Note: HyDE is experimental, default off

# ============ PHASE 2 FEATURES ============
# Hybrid Retrieval
ENABLE_HYBRID_SEARCH=True

# Reranking
ENABLE_RERANKING=True

# Context Compression
ENABLE_COMPRESSION=True
```

### Step 3: Run the Server

```bash
# Development
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Production
python main.py
```

API available at `http://localhost:8000`

## API Usage

### 1. Upload a Document

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@document.pdf" \
  -F "document_id=my_doc_001"
```

**Response:**
```json
{
  "status": "success",
  "filename": "document.pdf",
  "file_type": ".pdf",
  "document_id": "my_doc_001",
  "total_chunks": 42,
  "collection_name": "documents"
}
```

### 2. Query with Phase 3 Intelligence

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What does it do?"
  }'
```

**Response:**
```json
{
  "query": "What does it do?",
  "processed_query": "What are the main features and functionalities of the system?",
  "answer": "Based on the documentation, the system provides...",
  "contexts": [
    {
      "text": "The system offers three main capabilities...",
      "metadata": {
        "document_id": "my_doc_001",
        "source": "document.pdf",
        "chunk_index": 5,
        "score": 0.89,
        "fusion_score": 0.85,
        "rerank_score": 0.92
      }
    }
  ],
  "retrieval_count": 5,
  "retrieval_method": "hybrid_phase2_with_rewrite",
  "response_time_ms": 1847
}
```

Note the `processed_query` field showing how the query was rewritten.

### 3. Query with HyDE (if enabled)

```bash
# In .env: ENABLE_HYDE=True

curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "machine learning algorithms"
  }'
```

**Response:**
```json
{
  "query": "machine learning algorithms",
  "processed_query": "What are the different types of machine learning algorithms?",
  "answer": "...",
  "retrieval_method": "hyde_phase3",
  "response_time_ms": 2134
}
```

### 4. Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "services": {
    "embeddings": "loaded",
    "qdrant": "connected",
    "llm": "reachable",
    "bm25": "indexed",
    "reranker": "loaded",
    "query_intelligence": "active: query-rewriter, hyde"
  }
}
```

### 5. Root Info

```bash
curl http://localhost:8000/
```

**Response:**
```json
{
  "message": "Phase 3 RAG System API",
  "version": "3.0.0",
  "phase": "Phase 3 - Query Intelligence (Rewriter + HyDE)",
  "features": {
    "query_rewriting": true,
    "hyde": false,
    "hybrid_search": true,
    "reranking": true,
    "compression": true
  },
  "endpoints": {...}
}
```

## Phase 3 Features Explained

### Query Rewriter

**Purpose:** Transforms vague or poorly-formed queries into clearer search queries.

**How It Works:**
1. Checks if query is already clear (>5 words AND contains "?")
2. If not clear, sends to LLM with rewriting prompt
3. LLM rewrites the query to be more specific
4. Validates the rewritten query (3-200 characters)
5. Returns rewritten query for retrieval

**Example:**
```
Original:  "what is it"
Rewritten: "What is the primary purpose and functionality of the system?"

Original:  "features"
Rewritten: "What are the key features and capabilities?"

Original:  "How does authentication work in OAuth 2.0?"  
Rewritten: [No change - already clear]
```

**LangChain Integration:**
Uses `PromptTemplate` from LangChain for structured prompting:

```python
self.rewrite_template = PromptTemplate(
    input_variables=["query"],
    template="""Rewrite this search query to be more specific...
    Original query: {query}
    ...
    Rewritten query:"""
)
```

**Configuration:**
```env
ENABLE_QUERY_REWRITING=True  # Enable/disable
```

### HyDE (Hypothetical Document Embeddings)

**Purpose:** Improves retrieval by searching for documents similar to a hypothetical answer rather than the query itself.

**The Problem HyDE Solves:**
- Query: "What are the benefits?"
- Query embedding: Short, vague, high-level
- Document embeddings: Detailed, specific, technical
- **Semantic gap** between query and documents

**How HyDE Works:**
1. Takes the user's query (possibly rewritten)
2. Generates a hypothetical answer using LLM
3. Creates embedding of the hypothetical answer
4. Searches using the hypothetical answer's embedding
5. Returns documents similar to the hypothetical answer

**Example:**
```
Query: "What are the benefits of microservices?"

HyDE generates hypothetical answer:
"Microservices architecture offers several key benefits including 
improved scalability through independent service deployment, 
enhanced fault isolation preventing system-wide failures, 
technology diversity allowing teams to choose optimal tools, 
and faster development cycles through parallel team work..."

Search uses embedding of this detailed answer → Finds more relevant docs
```

**LangChain Integration:**
Uses `PromptTemplate` for generating hypothetical documents:

```python
self.hyde_template = PromptTemplate(
    input_variables=["question"],
    template="""Generate a detailed, factual answer...
    Question: {question}
    ...
    Answer:"""
)
```

**When to Use HyDE:**
- ✅ Good for: Open-ended questions, conceptual queries
- ❌ Not ideal for: Factual lookups, named entity searches
- ⚠️ Note: Adds LLM generation time (~1-3 seconds)

**Configuration:**
```env
ENABLE_HYDE=True   # Enable HyDE
ENABLE_HYDE=False  # Default: off (adds latency)
```

**Trade-offs:**
- **Pros**: Better semantic matching, handles vague queries
- **Cons**: Slower (~1-3s extra), can't use hybrid search (dense only)

### Query Intelligence Pipeline Decision Tree

```
User Query
    │
    ├─► Is ENABLE_QUERY_REWRITING=True?
    │   ├─ Yes: Rewrite query if vague
    │   └─ No: Use original query
    │
    ├─► Is ENABLE_HYDE=True?
    │   ├─ Yes: Generate hypothetical doc → Search with its embedding
    │   │         (Uses dense search only, then rerank + compress)
    │   └─ No: Continue to Phase 2 hybrid retrieval
    │
    └─► Hybrid Retrieval (Phase 2)
        ├─ Dense + Sparse fusion
        ├─ Reranking
        └─ Compression
```

## Configuration Options

### Phase 3 Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ENABLE_QUERY_REWRITING` | True | Enable query rewriting |
| `ENABLE_HYDE` | False | Enable HyDE (experimental, adds latency) |

### Phase 2 Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ENABLE_HYBRID_SEARCH` | True | Enable hybrid retrieval (dense + sparse) |
| `DENSE_WEIGHT` | 0.7 | Weight for vector search scores |
| `SPARSE_WEIGHT` | 0.3 | Weight for BM25 scores |
| `ENABLE_RERANKING` | True | Enable cross-encoder reranking |
| `RERANKER_MODEL` | ms-marco-MiniLM-L-6-v2 | Cross-encoder model |
| `RERANK_TOP_K` | 10 | Results after reranking |
| `ENABLE_COMPRESSION` | True | Enable context compression |
| `DEDUP_THRESHOLD` | 0.95 | Deduplication similarity threshold |
| `REDUNDANCY_THRESHOLD` | 0.85 | Redundancy removal threshold |
| `FINAL_TOP_K` | 5 | Final number of contexts |

### Phase 1 Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 512 | Document chunk size (tokens) |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Sentence transformer model |
| `EMBEDDING_DIM` | 384 | Embedding dimensions |
| `TOP_K` | 5 | Base retrieval count |

## Retrieval Methods

The system uses different retrieval methods based on configuration:

| Method | Features Used | Description |
|--------|--------------|-------------|
| `dense_phase1_with_rewrite` | Query Rewriter only | Rewritten query → Dense search |
| `hybrid_phase2_with_rewrite` | Query Rewriter + Hybrid | Rewritten query → Hybrid retrieval |
| `hyde_phase3` | Query Rewriter + HyDE | Rewritten query → HyDE → Dense search |

## Performance Characteristics

### Query Processing Time Breakdown

**Without HyDE (typical: 1-2 seconds):**
- Query Rewriting: ~500-1000ms
- Dense Search: ~50-200ms
- Sparse Search: ~20-100ms
- Reranking: ~100-300ms
- Compression: ~50-100ms
- LLM Generation: ~2-10s
- **Total**: ~2-12s

**With HyDE (typical: 2-4 seconds):**
- Query Rewriting: ~500-1000ms
- HyDE Generation: ~1000-3000ms (extra LLM call)
- Dense Search: ~50-200ms
- Reranking: ~100-300ms
- Compression: ~50-100ms
- LLM Generation: ~2-10s
- **Total**: ~3-15s

## Use Cases by Configuration

### Configuration 1: Maximum Quality (Slow)
```env
ENABLE_QUERY_REWRITING=True
ENABLE_HYDE=True
ENABLE_HYBRID_SEARCH=True
ENABLE_RERANKING=True
ENABLE_COMPRESSION=True
```
**Use For:** Research, complex queries, maximum accuracy
**Speed:** 3-15 seconds/query

### Configuration 2: Balanced (Recommended)
```env
ENABLE_QUERY_REWRITING=True
ENABLE_HYDE=False
ENABLE_HYBRID_SEARCH=True
ENABLE_RERANKING=True
ENABLE_COMPRESSION=True
```
**Use For:** General purpose, production systems
**Speed:** 2-12 seconds/query

### Configuration 3: Speed Priority
```env
ENABLE_QUERY_REWRITING=False
ENABLE_HYDE=False
ENABLE_HYBRID_SEARCH=True
ENABLE_RERANKING=False
ENABLE_COMPRESSION=False
```
**Use For:** Real-time chat, low-latency requirements
**Speed:** 1-8 seconds/query

### Configuration 4: Baseline
```env
ENABLE_QUERY_REWRITING=False
ENABLE_HYDE=False
ENABLE_HYBRID_SEARCH=False
ENABLE_RERANKING=False
ENABLE_COMPRESSION=False
```
**Use For:** Testing, minimal setup
**Speed:** 0.5-7 seconds/query

## How Query Rewriter Works (Technical Details)

### Implementation

Located in `rag_core.py` lines 600-657:

```python
class QueryRewriter:
    def __init__(self, llm_client: 'HFSpaceLLMClient'):
        self.llm = llm_client
        
        # LangChain PromptTemplate
        self.rewrite_template = PromptTemplate(
            input_variables=["query"],
            template="""Rewrite this search query to be more specific...
            Original query: {query}
            ...
            Rewritten query:"""
        )
    
    def rewrite(self, query: str) -> str:
        # Skip if already clear (>5 words + "?")
        if len(query.split()) > 5 and "?" in query:
            return query
        
        # Format prompt using LangChain
        prompt = self.rewrite_template.format(query=query)
        
        # Generate rewritten query
        rewritten = self.llm.generate(prompt)
        
        # Clean and validate
        rewritten = rewritten.strip().strip('"').strip("'")
        if len(rewritten) > 200 or len(rewritten) < 3:
            return query  # Fallback to original
        
        return rewritten
```

### Query Clarity Heuristic

The rewriter checks if a query is "already clear":
- **Criteria**: More than 5 words AND contains "?"
- **Rationale**: Complete questions tend to be clearer

**Examples:**
```python
"features"                           → Not clear (rewrite)
"what is it"                        → Not clear (rewrite)
"How does OAuth work?"              → Not clear (only 4 words, rewrite)
"What are the main features?"       → Clear (6 words + "?", skip)
"Explain the authentication flow"  → Not clear (no "?", rewrite)
```

## How HyDE Works (Technical Details)

### Implementation

Located in `rag_core.py` lines 663-713:

```python
class HyDEGenerator:
    def __init__(self, llm_client, encoder):
        self.llm = llm_client
        self.encoder = encoder
        
        self.hyde_template = PromptTemplate(
            input_variables=["question"],
            template="""Generate a detailed, factual answer...
            Question: {question}
            ...
            Answer:"""
        )
    
    def generate_hypothetical_doc(self, query: str) -> str:
        prompt = self.hyde_template.format(question=query)
        hypothetical_doc = self.llm.generate(prompt)
        return hypothetical_doc.strip()
    
    def get_hyde_embedding(self, query: str) -> List[float]:
        # Generate fake answer
        hypothetical_doc = self.generate_hypothetical_doc(query)
        
        # Embed the fake answer
        embedding = self.encoder.encode(hypothetical_doc)
        
        return embedding
```

### HyDE in the Pipeline

When HyDE is enabled (in `rag_pipeline.py` lines 124-150):

```python
if settings.ENABLE_HYDE and self.hyde_generator:
    # Get HyDE embedding
    hyde_embedding = self.hyde_generator.get_hyde_embedding(query)
    
    # Search using HyDE embedding
    contexts = self.vectordb.search(hyde_embedding, settings.HYBRID_TOP_K)
    
    # Apply reranking (still uses original query)
    if self.reranker:
        contexts = self.reranker.rerank(query, contexts, ...)
    
    # Apply compression
    if self.compressor:
        contexts = self.compressor.compress(contexts, ...)
```

**Note:** HyDE uses dense search only (can't easily integrate with BM25 sparse search since hypothetical doc may be very different from query tokens).

## Troubleshooting

### Issue: Query rewriting makes queries worse
**Solution:** Disable query rewriting: `ENABLE_QUERY_REWRITING=False`

### Issue: HyDE returns irrelevant results
**Cause:** Hypothetical answer doesn't match actual documents
**Solutions:**
- Disable HyDE: `ENABLE_HYDE=False`
- Use for conceptual queries only, not factual lookups
- Improve LLM quality/prompt

### Issue: Slow query performance with HyDE
**Expected:** HyDE adds 1-3 seconds (extra LLM call)
**Solutions:**
- Disable HyDE: `ENABLE_HYDE=False`
- Use faster LLM endpoint
- Cache HyDE results for repeated queries

### Issue: Query rewriter timeout
**Solution:** Increase `LLM_TIMEOUT` in config.py (default: 80s)

### Issue: "Query seems clear, skipping rewrite" but I want to force rewrite
**Solution:** Modify heuristic in `QueryRewriter.rewrite()` method

## LangChain Integration

This system uses LangChain's `PromptTemplate` for:

1. **QA Prompting** (Phase 1): `RAGPrompts.get_qa_prompt()`
2. **Query Rewriting** (Phase 3): `QueryRewriter.rewrite_template`
3. **HyDE Generation** (Phase 3): `HyDEGenerator.hyde_template`

**Benefits:**
- Structured prompt management
- Easy prompt versioning
- Variable interpolation
- Reusable templates

**Example:**
```python
template = PromptTemplate(
    input_variables=["query"],
    template="Rewrite: {query}"
)
prompt = template.format(query="user input")
```

## Project Structure

```
.
├── config.py              # Settings (Phases 1-3)
├── main.py                # FastAPI app (Phase 3)
├── rag_pipeline.py        # Orchestration (Phase 3)
├── rag_core.py            # Core components (Phases 1-3)
│   ├─ Phase 1: EmbeddingEncoder, QdrantVectorDB, HFSpaceLLMClient
│   ├─ Phase 2: BM25, HybridRetriever, Reranker, Compressor
│   └─ Phase 3: QueryRewriter, HyDEGenerator
├── requirements.txt       # Dependencies
└── .env                   # Environment variables (create this)
```

## Evolution Across Phases

### Phase 1: Foundation
- Basic vector search
- Document ingestion
- LLM generation

### Phase 2: Retrieval Enhancement
- Added BM25 sparse search
- Hybrid retrieval with fusion
- Cross-encoder reranking
- Context compression (dedup + redundancy)

### Phase 3: Query Intelligence (Current)
- **Query Rewriter**: Makes vague queries clearer
- **HyDE**: Searches using hypothetical answers
- All Phase 2 features still available
- Configurable feature toggling

## API Documentation

Interactive API docs available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Security Considerations

- Never commit `.env` file
- File upload size limited (10MB default)
- Input validation via Pydantic
- LLM timeout protection (80s)
- Query rewriting validation (3-200 chars)

## Future Enhancements

Potential improvements:
- Query expansion (multi-query generation)
- Adaptive retrieval (choose strategy based on query type)
- Caching for query rewrites and HyDE
- Streaming responses
- Multi-hop reasoning
- Conversation memory
- Fine-tuned rewriter model

## When to Use Each Phase

### Use Phase 1 (Baseline) When:
- Testing basic functionality
- Minimal latency requirements
- Simple, well-formed queries expected

### Use Phase 2 (Hybrid) When:
- Need better recall
- Mix of semantic and keyword-based queries
- Production systems with clear user queries

### Use Phase 3 (Query Intelligence) When:
- Users ask vague questions ("what is this?")
- Chatbot/conversational interface
- Need maximum retrieval quality
- Latency budget allows extra LLM calls

## Summary

Phase 3 introduces **query intelligence** to handle the real-world problem of poorly-formed user queries. The **QueryRewriter** makes vague questions clearer, while **HyDE** bridges the semantic gap between questions and answers. Combined with Phase 2's hybrid retrieval and Phase 1's foundation, this creates a robust, production-ready RAG system that handles a wide variety of user query styles.

The system is highly configurable—toggle each feature independently based on your quality/speed requirements. Start with all features enabled, then disable HyDE if latency is too high, or disable query rewriting if your users already write clear queries.
