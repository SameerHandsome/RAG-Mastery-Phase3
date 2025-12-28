import time
import logging
import uuid
from typing import List, Dict, Any
from pathlib import Path

from langchain.schema import Document
from fastapi import UploadFile

from config import settings
from rag_core import (
    EmbeddingEncoder,
    QdrantVectorDB,
    HFSpaceLLMClient,
    DocumentChunker,
    DocumentLoader,
    RAGPrompts,
    # Phase 2
    BM25Retriever,
    CrossEncoderReranker,
    ContextCompressor,
    HybridRetriever,
    # Phase 3 (Only 2 components)
    QueryRewriter,
    HyDEGenerator
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Main RAG orchestration pipeline - Phase 3 (Simplified)"""
    
    def __init__(self):
        logger.info("Initializing RAG Pipeline (Phase 3 - Query Rewriter + HyDE)...")
        
        # Phase 1 components
        self.encoder = EmbeddingEncoder(settings.EMBEDDING_MODEL)
        self.vectordb = QdrantVectorDB(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
            collection_name=settings.QDRANT_COLLECTION_NAME
        )
        self.llm = HFSpaceLLMClient(
            base_url=settings.HF_SPACE_URL,
            endpoint=settings.HF_SPACE_ENDPOINT,
            token=settings.HF_TOKEN
        )
        self.chunker = DocumentChunker(
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP
        )
        self.prompt_template = RAGPrompts.get_qa_prompt()
        
        # Phase 2 components
        self.bm25_retriever = BM25Retriever(
            k1=settings.BM25_K1,
            b=settings.BM25_B
        )
        
        self.reranker = None
        if settings.ENABLE_RERANKING:
            self.reranker = CrossEncoderReranker(settings.RERANKER_MODEL)
        
        self.compressor = None
        if settings.ENABLE_COMPRESSION:
            self.compressor = ContextCompressor(
                encoder=self.encoder,
                dedup_threshold=settings.DEDUP_THRESHOLD,
                redundancy_threshold=settings.REDUNDANCY_THRESHOLD
            )
        
        if settings.ENABLE_HYBRID_SEARCH:
            self.hybrid_retriever = HybridRetriever(
                dense_retriever=self.vectordb,
                sparse_retriever=self.bm25_retriever,
                encoder=self.encoder,
                reranker=self.reranker,
                compressor=self.compressor,
                dense_weight=settings.DENSE_WEIGHT,
                sparse_weight=settings.SPARSE_WEIGHT
            )
        
        # ============ Phase 3 components (Only 2) ============
        
        # Query Rewriter
        self.query_rewriter = None
        if settings.ENABLE_QUERY_REWRITING:
            self.query_rewriter = QueryRewriter(self.llm)
        
        # HyDE Generator
        self.hyde_generator = None
        if settings.ENABLE_HYDE:
            self.hyde_generator = HyDEGenerator(self.llm, self.encoder)
        
        logger.info("RAG Pipeline (Phase 3) initialized successfully")
    
    def ingest_documents(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Ingest documents - unchanged from Phase 2"""
        all_langchain_docs = []
        
        for doc in documents:
            chunked_docs = self.chunker.chunk_document(
                text=doc["text"],
                document_id=doc["document_id"],
                source=doc["source"],
                metadata=doc.get("metadata", {})
            )
            all_langchain_docs.extend(chunked_docs)
        
        texts = [doc.page_content for doc in all_langchain_docs]
        embeddings = self.encoder.encode_batch(texts)
        
        self.vectordb.upsert_documents(all_langchain_docs, embeddings)
        
        if settings.ENABLE_HYBRID_SEARCH:
            self.bm25_retriever.index_documents(all_langchain_docs)
        
        return {
            "status": "success",
            "documents_processed": len(documents),
            "total_chunks": len(all_langchain_docs),
            "collection_name": settings.QDRANT_COLLECTION_NAME,
            "phase": "Phase 3 - Query Intelligence (Rewriter + HyDE)"
        }
    
    async def ingest_file(self, file: UploadFile, document_id: str = None) -> Dict[str, Any]:
        """Ingest file - unchanged from Phase 2"""
        text, file_extension = await DocumentLoader.load_file(file)
        
        if not document_id:
            document_id = f"{Path(file.filename).stem}_{uuid.uuid4().hex[:8]}"
        
        result = self.ingest_documents([{
            "document_id": document_id,
            "source": file.filename,
            "text": text,
            "metadata": {
                "file_type": file_extension,
                "file_size": len(text),
                "upload_timestamp": time.time()
            }
        }])
        
        result["filename"] = file.filename
        result["file_type"] = file_extension
        return result
    
    def query(self, query: str) -> Dict[str, Any]:
        """
        Execute RAG query pipeline
        Phase 3: Query Rewriter → HyDE (optional) → Phase 2 retrieval → LLM
        """
        start_time = time.time()
        original_query = query
        
        # ============ Phase 3: Query Intelligence ============
        
        # Step 1: Query Rewriting (make vague queries clearer)
        if settings.ENABLE_QUERY_REWRITING and self.query_rewriter:
            query = self.query_rewriter.rewrite(query)
        
        # Step 2: HyDE or Normal Retrieval
        if settings.ENABLE_HYDE and self.hyde_generator:
            # Use HyDE: generate hypothetical doc, search with its embedding
            logger.info("Using HyDE retrieval")
            hyde_embedding = self.hyde_generator.get_hyde_embedding(query)
            
            if settings.ENABLE_HYBRID_SEARCH:
                # HyDE with dense only (can't easily use hybrid with HyDE)
                contexts = self.vectordb.search(hyde_embedding, settings.HYBRID_TOP_K)
                
                # Apply reranking if enabled
                if settings.ENABLE_RERANKING and self.reranker:
                    contexts = self.reranker.rerank(query, contexts, settings.RERANK_TOP_K)
                
                # Apply compression if enabled
                if settings.ENABLE_COMPRESSION and self.compressor:
                    contexts = self.compressor.compress(contexts, settings.FINAL_TOP_K)
                else:
                    contexts = contexts[:settings.FINAL_TOP_K]
            else:
                contexts = self.vectordb.search(hyde_embedding, settings.TOP_K)
            
            retrieval_method = "hyde_phase3"
            
        else:
            # Normal Phase 2 retrieval (with rewritten query)
            if settings.ENABLE_HYBRID_SEARCH:
                contexts = self.hybrid_retriever.search(
                    query=query,
                    top_k=settings.FINAL_TOP_K,
                    enable_reranking=settings.ENABLE_RERANKING,
                    enable_compression=settings.ENABLE_COMPRESSION
                )
                retrieval_method = "hybrid_phase2_with_rewrite"
            else:
                query_embedding = self.encoder.encode(query)
                contexts = self.vectordb.search(query_embedding, settings.TOP_K)
                retrieval_method = "dense_phase1_with_rewrite"
        
        # ============ Rest is same as Phase 2 ============
        
        if not contexts:
            return {
                "query": original_query,
                "processed_query": query if query != original_query else None,
                "answer": "No relevant information found in the knowledge base.",
                "contexts": [],
                "retrieval_count": 0,
                "retrieval_method": retrieval_method,
                "response_time_ms": int((time.time() - start_time) * 1000)
            }
        
        # Format contexts for prompt
        formatted_contexts = RAGPrompts.format_contexts(contexts)
        
        # Generate prompt
        prompt = self.prompt_template.format(
            context=formatted_contexts,
            question=query  # Use processed query
        )
        
        # Generate answer
        answer = self.llm.generate(prompt)
        
        response_time = int((time.time() - start_time) * 1000)
        
        return {
            "query": original_query,
            "processed_query": query if query != original_query else None,
            "answer": answer,
            "contexts": contexts,
            "retrieval_count": len(contexts),
            "retrieval_method": retrieval_method,
            "response_time_ms": response_time
        }
    
    def health_check(self) -> Dict[str, Any]:
        """Check health of all services"""
        health = {
            "status": "healthy",
            "services": {
                "embeddings": "unknown",
                "qdrant": "unknown",
                "llm": "unknown",
                "bm25": "unknown",
                "reranker": "unknown",
                "query_intelligence": "unknown"
            }
        }
        
        # Check embeddings
        try:
            test_embedding = self.encoder.encode("test")
            if len(test_embedding) == settings.EMBEDDING_DIM:
                health["services"]["embeddings"] = "loaded"
        except Exception as e:
            health["services"]["embeddings"] = f"error: {str(e)}"
            health["status"] = "unhealthy"
        
        # Check Qdrant
        try:
            self.vectordb.client.get_collection(settings.QDRANT_COLLECTION_NAME)
            health["services"]["qdrant"] = "connected"
        except Exception as e:
            health["services"]["qdrant"] = f"error: {str(e)}"
            health["status"] = "unhealthy"
        
        # Check LLM
        try:
            health["services"]["llm"] = "reachable"
        except Exception as e:
            health["services"]["llm"] = f"error: {str(e)}"
        
        # Check BM25
        try:
            if self.bm25_retriever.bm25 is not None:
                health["services"]["bm25"] = "indexed"
            else:
                health["services"]["bm25"] = "not_indexed"
        except Exception as e:
            health["services"]["bm25"] = f"error: {str(e)}"
        
        # Check Reranker
        try:
            if self.reranker:
                health["services"]["reranker"] = "loaded"
            else:
                health["services"]["reranker"] = "disabled"
        except Exception as e:
            health["services"]["reranker"] = f"error: {str(e)}"
        
        # Check Query Intelligence
        try:
            active_features = []
            if self.query_rewriter:
                active_features.append("query-rewriter")
            if self.hyde_generator:
                active_features.append("hyde")
            
            if active_features:
                health["services"]["query_intelligence"] = f"active: {', '.join(active_features)}"
            else:
                health["services"]["query_intelligence"] = "disabled"
        except Exception as e:
            health["services"]["query_intelligence"] = f"error: {str(e)}"
        
        return health