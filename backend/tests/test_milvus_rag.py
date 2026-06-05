import os
import sys

# Configure backend directory on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set test environment overrides before importing modules
os.environ.pop("MILVUS_URI", None)
os.environ["MILVUS_ADDRESS"] = "milvus_local.db"
os.environ["POSTGRES_URL"] = "sqlite:///metadata.db"
os.environ["REDIS_URL"] = "none"  # Use local mock cache

# Clean Milvus Lite directory to prevent WinError 183 file locking conflicts
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
milvus_db_path = os.path.join(base_dir, "milvus_local.db")
if os.path.exists(milvus_db_path):
    import shutil
    import time
    for attempt in range(3):
        try:
            shutil.rmtree(milvus_db_path)
            print("OK: Cleaned milvus_local.db directory at start.")
            break
        except Exception as e:
            time.sleep(0.5)

from app.database.models import init_db, engine, Candidate, Document, EvaluationRecord
from sqlmodel import Session, select
from app.ingestion.parser import DocumentParser
from app.api.routes.candidate import extract_candidate_metadata
from app.chunking.strategy import CandidateAwareChunking
from app.embedding.embedder import Embedder
from app.vectorstore.connection import VectorStoreConnection
from app.retrieval.hybrid import HybridRetriever
from app.reranker.compressor import CrossEncoderReranker
from app.llm.client import OllamaClient
from app.evaluation.evaluator import FaithfulnessEvaluator

def run_integration_pipeline():
    print("=== STARTING TALENTSCREEN RAG PIPELINE INTEGRATION TEST ===")
    
    # Instantiate DB Connection early for cleanup
    db_conn = VectorStoreConnection()
    
    # 1. Initialize metadata database schemas
    init_db()
    print("OK: Metadata SQL database schemas initialized.")
    
    resume_path = os.path.join(base_dir, "data", "sample_documents", "resume_john_doe.txt")
    notes_path = os.path.join(base_dir, "data", "sample_documents", "interview_notes_john_doe.txt")
    
    # Clean SQL database tables and Milvus collection to guarantee a clean test run
    from sqlmodel import SQLModel
    try:
        SQLModel.metadata.drop_all(engine)
        SQLModel.metadata.create_all(engine)
    except Exception as e:
        print(f"SQL clean warning: {e}")
        
    try:
        if db_conn.client and db_conn.client.has_collection(db_conn.collection_name):
            db_conn.client.drop_collection(db_conn.collection_name)
        db_conn.create_collection_if_not_exists()
    except Exception as e:
        print(f"Milvus clean warning: {e}")
    
    # 2. Parse Documents
    parser = DocumentParser()
    parsed_resume = parser.parse_file(resume_path)
    parsed_notes = parser.parse_file(notes_path)
    
    assert parsed_resume["content"] is not None
    assert parsed_notes["content"] is not None
    print("OK: Parsing documents successful.")
    
    # 3. Extract Candidate metadata and save to SQL Database
    candidate_meta = extract_candidate_metadata(parsed_resume["content"])
    print(f"Parsed Candidate Metadata:\n- Name: {candidate_meta['name']}\n- Experience: {candidate_meta['experience']} years\n- Skills: {candidate_meta['skills']}")
    
    with Session(engine) as session:
        candidate = Candidate(
            name=candidate_meta["name"],
            experience=candidate_meta["experience"],
            summary=candidate_meta["summary"]
        )
        candidate.skills = candidate_meta["skills"]
        candidate.projects = candidate_meta["projects"]
        candidate.companies = candidate_meta["companies"]
        
        session.add(candidate)
        session.commit()
        session.refresh(candidate)
        
        candidate_id = candidate.id
        print(f"OK: Saved Candidate record to SQL database with ID: {candidate_id}")
        
        # Save Document references
        doc1 = Document(filename=parsed_resume["filename"], filepath=resume_path, doc_type="resume", candidate_id=candidate_id)
        doc2 = Document(filename=parsed_notes["filename"], filepath=notes_path, doc_type="interview_notes", candidate_id=candidate_id)
        session.add(doc1)
        session.add(doc2)
        session.commit()
        print("OK: Saved Document references to SQL database.")
        
    # 4. Semantic Chunking (Parent-Child Strategy)
    chunker = CandidateAwareChunking()
    chunks = chunker.split_document(parsed_resume["content"], strategy="parent-child")
    print(f"Parent-Child chunks created: {len(chunks)}")
    assert len(chunks) > 0
    
    # Enrich metadata for Milvus filters
    for chk in chunks:
        chk["metadata"]["candidate_id"] = str(candidate_id)
        chk["metadata"]["doc_type"] = "resume"
        chk["metadata"]["experience"] = float(candidate_meta["experience"])
        
    # 5. Embed text chunks
    embedder = Embedder()
    texts = [c["content"] for c in chunks]
    embeddings = embedder.embed_batch(texts)
    
    assert len(embeddings) == len(chunks)
    assert len(embeddings[0]) == 384
    print("OK: Embedding batches successfully generated.")
    
    # 6. Insert vectors into Milvus (Milvus Lite in-memory file database)
    db_conn.upsert_chunks(chunks, embeddings)
    print("OK: Chunks successfully loaded and indexed in Milvus.")
    
    # 7. Query Rewriting and Retrieval
    retriever = HybridRetriever(db_conn, embedder)
    query = "Find backend engineers with Python experience"
    print(f"\nUser Query: '{query}'")
    
    # Set experience threshold metadata filter
    filter_dict = {"experience": 2.0, "doc_type": "resume"}
    retrieved = retriever.retrieve(query, limit=5, filter_dict=filter_dict)
    
    print(f"Hybrid retrieval fetched {len(retrieved)} matching chunks.")
    assert len(retrieved) > 0
    for idx, hit in enumerate(retrieved):
        print(f"  [{idx+1}] RRF score: {hit['score']:.4f} | Experience: {hit['metadata']['experience']} years | Snippet: {hit['content'][:60]}...")
        
    # 8. Rerank matches
    reranker = CrossEncoderReranker()
    reranked, safety_passed = reranker.rerank(query, retrieved)
    print(f"Reranking safety check passed: {safety_passed}")
    assert safety_passed is True
    
    # 9. Format Context Block
    context_blocks = []
    for idx, chunk in enumerate(reranked):
        parent_text = chunk["metadata"].get("parent_text")
        text_to_use = parent_text if parent_text else chunk["content"]
        context_blocks.append(
            f"[{idx+1}] Candidate: {candidate_meta['name']}\n"
            f"Experience: {candidate_meta['experience']} years\n"
            f"Skills: {', '.join(candidate_meta['skills'])}\n"
            f"Text: {text_to_use}"
        )
    context_str = "\n\n".join(context_blocks)
    
    # 10. Generate LLM Answer via Ollama Client
    llm = OllamaClient()
    system_instruction = "You are a senior recruiter assistant."
    prompt = (
        "Task:\nAnswer the question using ONLY the given context.\n\nContext:\n"
        f"{context_str}\n\nQuestion:\n{query}\n\nAnswer:"
    )
    answer = llm.generate_response(system_instruction, prompt)
    print(f"\nGenerated Answer:\n{answer}\n")
    
    # 11. Run Faithfulness Groundedness Evaluation
    evaluator = FaithfulnessEvaluator()
    eval_res = evaluator.evaluate(context=context_str, answer=answer)
    print(f"Faithfulness Evaluation Score: {eval_res['faithfulness_score']}")
    print(f"Explanation: {eval_res['explanation']}")
    assert eval_res["faithfulness_score"] >= 0.0
    
    # Save evaluation audit record
    with Session(engine) as session:
        record = EvaluationRecord(
            query=query,
            answer=answer,
            faithfulness_score=eval_res["faithfulness_score"],
            explanation=eval_res["explanation"]
        )
        session.add(record)
        session.commit()
        print("OK: Groundedness audit record saved to database.")

    print("\nOK: Pipeline integration test successfully completed. All assertions passed!")

if __name__ == "__main__":
    run_integration_pipeline()
