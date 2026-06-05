import os
import sys

# Add backend directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set dummy key for configuration validation during testing
os.environ["GEMINI_API_KEY"] = "mock_api_key"
os.environ["QDRANT_URL"] = ":memory:"

from app.ingestion.parser import DocumentParser
from app.chunking.strategy import CandidateAwareChunking
from app.embedding.embedder import Embedder
from app.vectorstore.connection import VectorStoreConnection
from app.retrieval.hybrid import HybridRetriever
from app.reranker.compressor import CrossEncoderReranker

def test_full_rag_pipeline():
    print("=== Testing RAG Ingestion Pipeline ===")
    
    # 1. Resolve paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    resume_path = os.path.join(base_dir, "data", "sample_documents", "resume_john_doe.txt")
    notes_path = os.path.join(base_dir, "data", "sample_documents", "interview_notes_john_doe.txt")
    
    print(f"Reading sample files:\n- {resume_path}\n- {notes_path}")
    
    # 2. Parse documents
    parser = DocumentParser()
    parsed_resume = parser.parse_file(resume_path)
    parsed_notes = parser.parse_file(notes_path)
    
    assert parsed_resume["content"] is not None
    assert parsed_notes["content"] is not None
    print("OK: Parsing successful.")
    
    # 3. Chunk documents
    chunker = CandidateAwareChunking()
    resume_chunks = chunker.split_document(parsed_resume)
    notes_chunks = chunker.split_document(parsed_notes)
    
    print(f"Resume chunks count: {len(resume_chunks)}")
    print(f"Notes chunks count: {len(notes_chunks)}")
    assert len(resume_chunks) > 0
    assert len(notes_chunks) > 0
    print("OK: Semantic chunking successful.")
    
    # 4. Embed chunks
    embedder = Embedder()
    all_chunks = resume_chunks + notes_chunks
    texts = [c["content"] for c in all_chunks]
    embeddings = embedder.embed_batch(texts)
    
    assert len(embeddings) == len(all_chunks)
    assert len(embeddings[0]) == 384  # Default all-MiniLM-L6-v2 embedding dimensions
    print(f"OK: Embedding generation successful (dimensions: {len(embeddings[0])}).")
    
    # 5. Connect and index in-memory
    db_conn = VectorStoreConnection()
    db_conn.upsert_chunks(all_chunks, embeddings)
    
    # Scroll and confirm count
    all_docs = db_conn.get_all_documents()
    print(f"Unique documents stored: {[d['filename'] for d in all_docs]}")
    assert len(all_docs) >= 2
    print("OK: Qdrant indexing successful.")
    
    # 6. Retrieve using Hybrid Search
    retriever = HybridRetriever(db_conn, embedder)
    query = "Does John Doe know Kubernetes and Docker?"
    retrieved = retriever.retrieve(query, limit=5)
    
    print(f"\nQuery: '{query}'")
    print(f"Retrieved {len(retrieved)} results from hybrid search.")
    assert len(retrieved) > 0
    for idx, hit in enumerate(retrieved):
        print(f"  [{idx+1}] Score: {hit['score']:.4f} | Source: {hit['metadata']['filename']} | Section: {hit['section']}")
    
    # 7. Cross-Encoder reranking and safety check
    reranker = CrossEncoderReranker()
    reranked, safety_passed = reranker.rerank(query, retrieved)
    
    print(f"\nReranking results (Safety Passed: {safety_passed}):")
    assert safety_passed is True
    for idx, hit in enumerate(reranked):
        print(f"  [{idx+1}] Rerank Score: {hit['rerank_score']:.4f} | Source: {hit['metadata']['filename']} | Content Snippet: {hit['content'][:80]}...")
    
    print("\nOK: Full RAG pipeline test complete. All assertions passed!")

if __name__ == "__main__":
    test_full_rag_pipeline()
