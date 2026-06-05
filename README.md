# Talentscreen – RAG Recruiting Assistant (Phase 1 POC)

Talentscreen is an enterprise-grade AI-powered recruiting assistant modeled after advanced call center RAG systems. It ingests candidate data (resumes, interview notes, rubrics, and job descriptions), performs semantic-aware chunking, runs hybrid search (semantic + BM25 keyword matching), filters weak evidence via a cross-encoder reranker, and outputs strictly grounded candidate evaluations.

---

## System Architecture

```
c:\Users\dhira\OneDrive\Desktop\rag/
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI App entrypoint
│   │   ├── config/               # App configuration
│   │   ├── ingestion/            # Document parsers (PDF, text)
│   │   ├── chunking/             # Candidate-aware parsing strategies
│   │   ├── embedding/            # Local vector embedding generation
│   │   ├── vectorstore/          # Qdrant client connection and setup
│   │   ├── retrieval/            # Hybrid vector + BM25 query retriever
│   │   ├── reranker/             # MS-MARCO Cross-Encoder reranker
│   │   ├── llm/                  # Gemini Client interface
│   │   ├── prompts/              # Grounded evaluation prompt templates
│   │   ├── api/                  # FastAPI router routes & schemas
│   │   └── agents/               # Placeholder for multi-agent expansion (Phase 2)
│   │
│   ├── requirements.txt          # Python dependencies
│   └── .env.example              # Environment variables template
│
├── data/
│   └── sample_documents/         # Test Resumes, JDs, and Rubrics
│
├── docker-compose.yml            # Local Qdrant container setup
└── README.md                     # Documentation
```

---

## Setup & Running Guide

### 1. Vector Database Setup
Use Docker to spin up Qdrant:
```bash
docker-compose up -d
```
Verify Qdrant is running at `http://localhost:6333`.

### 2. Backend Setup
1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Create and activate a python virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy the environment template and configure your `GEMINI_API_KEY`:
   ```bash
   copy .env.example .env
   ```

### 3. Run the Backend
Launch the development server:
```bash
uvicorn app.main:app --reload
```
The application will run at `http://localhost:8000`. You can test the endpoints interactively via Swagger UI at `http://localhost:8000/docs`.
