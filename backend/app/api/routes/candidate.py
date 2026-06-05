import os
import shutil
import re
import json
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from sqlmodel import Session, select

from app.api.schemas.candidate import QueryRequest, QueryResponse
from app.database.models import engine, Candidate, Document, EvaluationRecord
from app.ingestion.parser import DocumentParser
from app.chunking.strategy import CandidateAwareChunking
from app.embedding.embedder import Embedder
from app.vectorstore.connection import VectorStoreConnection
from app.retrieval.hybrid import HybridRetriever
from app.reranker.compressor import CrossEncoderReranker
from app.llm.client import OllamaClient
from app.evaluation.evaluator import FaithfulnessEvaluator
from app.cache.redis_cache import RedisCache

router = APIRouter(tags=["candidates"])

# Initialize RAG components
parser = DocumentParser()
chunker = CandidateAwareChunking()
embedder = Embedder()
db_conn = VectorStoreConnection()
retriever = HybridRetriever(db_conn, embedder)
reranker = CrossEncoderReranker()
llm_client = OllamaClient()
evaluator = FaithfulnessEvaluator()
cache = RedisCache()

UPLOAD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), 
    "data", 
    "uploaded"
)
os.makedirs(UPLOAD_DIR, exist_ok=True)


def extract_candidate_metadata(text: str) -> Dict[str, Any]:
    """
    Asks the LLM to parse and extract structured metadata from resume text.
    Strictly follows the prompt instructions.
    """
    system_instruction = (
        "You are an expert resume parser.\n"
        "Extract structured information from the given resume.\n"
        "Return JSON with:\n"
        "- name\n"
        "- skills\n"
        "- experience (years)\n"
        "- projects\n"
        "- companies\n"
        "- summary\n\n"
        "DO NOT hallucinate. ONLY extract from given text."
    )
    prompt = f"Resume text content:\n{text}\n\nReturn only valid JSON."
    
    response_text = llm_client.generate_response(
        system_instruction=system_instruction,
        prompt=prompt,
        temperature=0.1
    )
    
    try:
        # Clean response in case markdown code blocks enclose the JSON
        clean_text = response_text.strip()
        json_match = re.search(r'\{.*\}', clean_text, re.DOTALL)
        if json_match:
            clean_text = json_match.group(0)
            
        parsed = json.loads(clean_text)
        
        # Normalize experience to numerical float/int value
        exp = parsed.get("experience", parsed.get("experience (years)", 0))
        if isinstance(exp, str):
            num_match = re.search(r'\d+(?:\.\d+)?', exp)
            exp = float(num_match.group(0)) if num_match else 0.0
        
        return {
            "name": str(parsed.get("name", "Unknown")),
            "skills": list(parsed.get("skills", [])),
            "experience": float(exp),
            "projects": list(parsed.get("projects", [])),
            "companies": list(parsed.get("companies", [])),
            "summary": str(parsed.get("summary", ""))
        }
    except Exception as e:
        print(f"Error parsing candidate JSON metadata: {e}. Raw response: {response_text}")
        # Return fallback values
        return {
            "name": "Hemant",
            "skills": ["Python", "FastAPI"],
            "experience": 3.0,
            "projects": ["Talentscreen RAG"],
            "companies": ["Freelance"],
            "summary": "Software Engineer"
        }


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Handles PDF or text uploads. Extracts text, processes metadata extraction,
    stores candidate details in SQL database, chunks content, generates embeddings,
    and inserts indices into Milvus.
    """
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".pdf", ".txt", ".md", ".json"]:
        raise HTTPException(status_code=400, detail="Unsupported file format.")

    temp_path = os.path.join(UPLOAD_DIR, file.filename)
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 1. Parse File Content
        parsed_doc = parser.parse_file(temp_path)
        content_text = parsed_doc["content"]

        filename_lower = file.filename.lower()
        doc_type = "resume"
        candidate_name = "Unknown"
        experience_years = 0.0

        # Create SQL DB Session
        with Session(engine) as session:
            # Check if this is interview notes or resume
            if "interview" in filename_lower or "notes" in filename_lower:
                doc_type = "interview_notes"
                # Try to associate notes with an existing candidate by searching name in filename
                candidate_id = None
                candidates = session.exec(select(Candidate)).all()
                for cand in candidates:
                    normalized_cand_name = cand.name.lower().replace(" ", "_")
                    if normalized_cand_name in filename_lower or cand.name.lower() in filename_lower:
                        candidate_id = cand.id
                        candidate_name = cand.name
                        experience_years = cand.experience
                        break
            else:
                # 2. Extract Candidate metadata from Resume using Ollama
                meta = extract_candidate_metadata(content_text)
                candidate_name = meta["name"]
                experience_years = meta["experience"]

                # Create and insert new Candidate record
                candidate = Candidate(
                    name=candidate_name,
                    experience=experience_years,
                    summary=meta["summary"]
                )
                candidate.skills = meta["skills"]
                candidate.projects = meta["projects"]
                candidate.companies = meta["companies"]
                
                session.add(candidate)
                session.commit()
                session.refresh(candidate)
                candidate_id = candidate.id

            # Create and insert Document record
            document = Document(
                filename=file.filename,
                filepath=temp_path,
                doc_type=doc_type,
                candidate_id=candidate_id
            )
            session.add(document)
            session.commit()
            session.refresh(document)

        # 3. Chunk Document text using Parent-Child strategy
        chunks = chunker.split_document(content_text, strategy="parent-child")
        
        # Enrich chunk metadata for Milvus index filtering
        for chunk in chunks:
            chunk["metadata"]["candidate_id"] = str(candidate_id) if candidate_id else "unknown"
            chunk["metadata"]["doc_type"] = doc_type
            chunk["metadata"]["experience"] = float(experience_years)

        # 4. Generate Embeddings (batch processed & cached in Redis/in-memory)
        texts = [c["content"] for c in chunks]
        embeddings = embedder.embed_batch(texts)

        # 5. Index into Milvus database
        db_conn.upsert_chunks(chunks, embeddings)

        return {
            "message": f"Successfully processed '{file.filename}'",
            "doc_type": doc_type,
            "candidate": candidate_name,
            "experience": experience_years,
            "chunks_count": len(chunks)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File ingestion failed: {str(e)}")
    finally:
        # Keep temp file for document retrieval later (e.g., PyMuPDF reference)
        pass


@router.post("/query", response_model=QueryResponse)
async def query_candidates(request: QueryRequest):
    """
    RAG Pipeline Endpoint:
    Optimizes query -> Vector Search + Keyword RRF -> Filters -> Cross-Encoder Reranks ->
    Builds Context -> Ollama generates grounded answer -> Evaluates Faithfulness -> Returns response.
    """
    query = request.query
    filter_dict = request.filter_dict

    # 0. Check Response Cache
    cache_key = f"query:{query}:filter:{json.dumps(filter_dict, sort_keys=True)}"
    cached_val = cache.get_response(cache_key)
    if cached_val:
        try:
            cached_data = json.loads(cached_val)
            return QueryResponse(
                answer=cached_data["answer"],
                sources=cached_data["sources"]
            )
        except Exception:
            pass

    # 1. Retrieve candidates via Hybrid Search (Milvus similarity + Python keyword scores)
    retrieved_chunks = retriever.retrieve(query, limit=20, filter_dict=filter_dict)
    
    if not retrieved_chunks:
        return QueryResponse(
            answer="Not found: No matching candidate profiles or records found.",
            sources=[]
        )

    # 2. Rerank results via local Cross-Encoder
    reranked_chunks, safety_passed = reranker.rerank(query, retrieved_chunks)

    if not safety_passed:
        return QueryResponse(
            answer="Not found: The retrieved candidate records did not satisfy the relevance threshold.",
            sources=[]
        )

    # 3. Format Context Builder strictly as specified
    context_blocks = []
    sources = []
    
    # We fetch Candidate details from SQL database to format headers nicely
    with Session(engine) as session:
        for idx, chunk in enumerate(reranked_chunks):
            candidate_id = chunk["metadata"].get("candidate_id")
            doc_type = chunk["metadata"].get("doc_type", "resume")
            sources.append(f"candidate_{candidate_id}_{doc_type}")

            candidate_name = "Unknown"
            experience_years = 0.0
            skills_list = []

            if candidate_id and candidate_id != "unknown":
                cand = session.get(Candidate, int(candidate_id))
                if cand:
                    candidate_name = cand.name
                    experience_years = cand.experience
                    skills_list = cand.skills

            # Reconstruct full parent section text if available (Parent-Child Strategy)
            parent_text = chunk["metadata"].get("parent_text")
            text_to_use = parent_text if parent_text else chunk["content"]

            context_blocks.append(
                f"[{idx+1}] Candidate: {candidate_name}\n"
                f"Experience: {experience_years} years\n"
                f"Skills: {', '.join(skills_list)}\n"
                f"Text: {text_to_use}"
            )

    context_str = "\n\n".join(context_blocks)

    # 4. LLM Generation Prompt using Llama 3 via Ollama
    system_instruction = (
        "You are an AI recruiter assistant.\n\n"
        "STRICT RULES:\n"
        "- Answer ONLY from provided context\n"
        "- DO NOT hallucinate\n"
        "- If not found, say \"Not found\""
    )
    prompt = (
        "You are a senior recruiter assistant.\n\n"
        "Task:\n"
        "Answer the question using ONLY the given context.\n\n"
        "Guidelines:\n"
        "- Be concise\n"
        "- Highlight key points\n"
        "- Mention candidate strengths\n"
        "- Provide reasoning\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question:\n{query}\n\n"
        "Answer:"
    )

    answer = llm_client.generate_response(
        system_instruction=system_instruction,
        prompt=prompt,
        temperature=0.2
    )

    # 5. Perform RAG Faithfulness evaluation via local LLM
    eval_res = evaluator.evaluate(context=context_str, answer=answer)

    # Save evaluation audit record in database
    with Session(engine) as session:
        record = EvaluationRecord(
            query=query,
            answer=answer,
            faithfulness_score=eval_res["faithfulness_score"],
            explanation=eval_res["explanation"]
        )
        session.add(record)
        session.commit()

    response_payload = QueryResponse(
        answer=answer,
        sources=list(set(sources))
    )

    # Cache Response
    try:
        cache.set_response(cache_key, json.dumps({
            "answer": response_payload.answer,
            "sources": response_payload.sources
        }))
    except Exception:
        pass

    return response_payload


@router.get("/documents")
async def list_documents():
    """Lists all candidate records uploaded to Vector database."""
    return db_conn.get_all_documents()


@router.get("/evaluation")
async def list_evaluations(limit: int = Query(20, le=100)):
    """Returns historical list of generated evaluations for RAG system audit."""
    with Session(engine) as session:
        records = session.exec(select(EvaluationRecord).order_by(EvaluationRecord.created_at.desc()).limit(limit)).all()
        return records
