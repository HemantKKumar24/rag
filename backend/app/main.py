from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config.config import settings
from app.api.routes.candidate import router as candidate_router
from app.database.models import init_db

app = FastAPI(
    title=settings.APP_NAME,
    description="Enterprise-grade RAG Recruiting Assistant for Talentscreen",
    version="1.0.0",
    debug=settings.DEBUG
)

# Enable CORS for external frontend calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def on_startup():
    # Initialize SQLite / Postgres database schemas
    init_db()

# Mount candidate route handlers
app.include_router(candidate_router)

@app.get("/", tags=["status"])
async def status_check():
    """Health check endpoint confirming backend operational status."""
    return {
        "status": "online",
        "app_name": settings.APP_NAME,
        "database": "initialized",
        "vector_store": "Milvus"
    }
