import json
from datetime import datetime
from typing import List, Optional
from sqlmodel import SQLModel, Field, create_engine, Session
from app.config.config import settings

class Candidate(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    skills_json: str = Field(default="[]")  # List of skills serialized as JSON string
    experience: float = 0.0
    projects_json: str = Field(default="[]")
    companies_json: str = Field(default="[]")
    summary: str

    @property
    def skills(self) -> List[str]:
        try:
            return json.loads(self.skills_json)
        except Exception:
            return []

    @skills.setter
    def skills(self, val: List[str]):
        self.skills_json = json.dumps(val)

    @property
    def projects(self) -> List[str]:
        try:
            return json.loads(self.projects_json)
        except Exception:
            return []

    @projects.setter
    def projects(self, val: List[str]):
        self.projects_json = json.dumps(val)

    @property
    def companies(self) -> List[str]:
        try:
            return json.loads(self.companies_json)
        except Exception:
            return []

    @companies.setter
    def companies(self, val: List[str]):
        self.companies_json = json.dumps(val)

class Document(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    filename: str
    filepath: str
    doc_type: str  # "resume", "interview_notes", "jd"
    candidate_id: Optional[int] = Field(default=None, foreign_key="candidate.id")
    created_at: datetime = Field(default_factory=datetime.utcnow)

class EvaluationRecord(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    query: str
    answer: str
    faithfulness_score: float
    explanation: str
    created_at: datetime = Field(default_factory=datetime.utcnow)

# Resolve database engine configurations
# Supports PostgreSQL urls or SQLite file paths
engine = create_engine(settings.POSTGRES_URL, echo=False)

def init_db():
    SQLModel.metadata.create_all(engine)

def get_session():
    with Session(engine) as session:
        yield session
