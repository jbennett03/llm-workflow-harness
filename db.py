"""Database models for persisting workflow runs and evaluation results."""

import datetime as dt
import uuid

from sqlalchemy import Column, DateTime, Float, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.config import settings


class Base(DeclarativeBase):
    pass


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class WorkflowRun(Base):
    __tablename__ = "workflow_runs"

    id = Column(String, primary_key=True, default=_uuid)
    prompt = Column(Text, nullable=False)
    final_output = Column(Text, nullable=True)
    model_used = Column(String, nullable=True)
    latency_ms = Column(Float, nullable=True)
    estimated_cost_usd = Column(Float, nullable=True)
    failure_mode = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id = Column(String, primary_key=True, default=_uuid)
    case_id = Column(String, nullable=False)
    prompt = Column(Text, nullable=False)
    output = Column(Text, nullable=True)
    score = Column(Float, nullable=False)
    passed = Column(String, nullable=False)  # "pass" / "fail"
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_utcnow)


# SQLite needs check_same_thread=False when used from FastAPI's threadpool.
_connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_session() -> Session:
    return SessionLocal()
