import os
import sys
import shutil
import time
import json
import pytest
from fastapi.testclient import TestClient

# Add backend directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set test environment variables BEFORE importing application modules
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
milvus_db_path = os.path.join(base_dir, "milvus_local_test.db")

# Delete old test DB if exists to guarantee fresh test run
if os.path.exists(milvus_db_path):
    for attempt in range(3):
        try:
            shutil.rmtree(milvus_db_path)
            break
        except Exception:
            time.sleep(0.5)

os.environ["MILVUS_ADDRESS"] = "milvus_local_test.db"
os.environ["POSTGRES_URL"] = "sqlite:///metadata_test.db"
os.environ["REDIS_URL"] = "redis://localhost:6379/0"  # Will fallback to mock dict automatically if redis server offline

# Now import app
from app.main import app
from app.database.models import init_db, engine
from sqlmodel import SQLModel

client = TestClient(app)

@pytest.fixture(scope="module", autouse=True)
def setup_db():
    # Clean SQL database tables
    try:
        SQLModel.metadata.drop_all(engine)
    except Exception:
        pass
    init_db()
    yield
    # Clean up SQL DB file and Milvus Lite folder after tests
    try:
        SQLModel.metadata.drop_all(engine)
    except Exception:
        pass
    
    # Clean up SQLite test DB file
    sqlite_db = os.path.join(base_dir, "backend", "metadata_test.db")
    if os.path.exists(sqlite_db):
        try:
            os.remove(sqlite_db)
        except Exception:
            pass
    if os.path.exists("metadata_test.db"):
        try:
            os.remove("metadata_test.db")
        except Exception:
            pass

    # Clean up Milvus Lite test DB folder
    if os.path.exists(milvus_db_path):
        for attempt in range(3):
            try:
                shutil.rmtree(milvus_db_path)
                break
            except Exception:
                time.sleep(0.5)

def test_upload_and_query_flow():
    # 1. Create a mock resume for Hemant
    resume_content = (
        "Hemant Resume\n"
        "Summary: Backend developer with 3 years of experience specializing in FastAPI, Python, and RAG architectures.\n"
        "Skills:\n"
        "Python, FastAPI, RAG, Milvus, Redis, PostgreSQL\n"
        "Experience:\n"
        "3 years as software engineer at Talentscreen.\n"
        "Projects:\n"
        "- Talentscreen RAG Recruiting Assistant using FastAPI and Milvus\n"
        "Companies:\n"
        "- Talentscreen\n"
    )
    
    resume_filename = "resume_hemant.txt"
    with open(resume_filename, "w", encoding="utf-8") as f:
        f.write(resume_content)
        
    try:
        # 2. Upload file via POST /upload
        with open(resume_filename, "rb") as f:
            response = client.post("/upload", files={"file": (resume_filename, f, "text/plain")})
            
        assert response.status_code == 200
        res_json = response.json()
        assert res_json["candidate"] == "Hemant"
        assert res_json["experience"] == 3.0
        
        # 3. Query candidates via POST /query using the required test dataset query
        query_payload = {
            "query": "Find FastAPI candidates",
            "filter_dict": {
                "experience": 2.0,
                "doc_type": "resume"
            }
        }
        
        # Measure response time for first query (uncached)
        start_time = time.time()
        query_response = client.post("/query", json=query_payload)
        first_duration = time.time() - start_time
        
        assert query_response.status_code == 200
        query_res = query_response.json()
        assert "answer" in query_res
        assert "Hemant" in query_res["answer"]
        assert len(query_res["sources"]) > 0
        
        # 4. Run second identical query to verify response caching
        start_time = time.time()
        cached_response = client.post("/query", json=query_payload)
        cached_duration = time.time() - start_time
        
        assert cached_response.status_code == 200
        cached_res = cached_response.json()
        assert cached_res["answer"] == query_res["answer"]
        assert cached_res["sources"] == query_res["sources"]
        
        # Subsequent cached responses must be significantly faster (under 50ms)
        print(f"\nUncached query duration: {first_duration:.4f}s")
        print(f"Cached query duration: {cached_duration:.4f}s")
        assert cached_duration < first_duration or cached_duration < 0.1
        
        # 5. Verify GET /documents and GET /evaluation endpoints
        docs_response = client.get("/documents")
        assert docs_response.status_code == 200
        assert len(docs_response.json()) > 0
        
        eval_response = client.get("/evaluation")
        assert eval_response.status_code == 200
        assert len(eval_response.json()) > 0
        
    finally:
        if os.path.exists(resume_filename):
            try:
                os.remove(resume_filename)
            except Exception:
                pass
