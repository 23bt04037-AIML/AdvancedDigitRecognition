"""Database engine, session factory, and FastAPI dependency."""
import os
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from dotenv import load_dotenv
import logging

load_dotenv()
logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./digit_recognition.db",
)

# SQLite does not support pool_size and max_overflow. Set them only for other DBs.
engine_args = {
    "pool_pre_ping": True,
    "echo": False,
}
if DATABASE_URL.startswith("sqlite"):
    engine_args["connect_args"] = {"check_same_thread": False}
else:
    engine_args["pool_size"] = 10
    engine_args["max_overflow"] = 20

engine = create_engine(
    DATABASE_URL,
    **engine_args
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables():
    from backend.database.models import PredictionLog, AuditLog, RuntimeLog, ModelMetrics  # noqa
    Base.metadata.create_all(bind=engine)
    logger.info("All database tables created / verified.")


def check_connection() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Database connection OK.")
        return True
    except Exception as exc:
        logger.error(f"Database connection FAILED: {exc}")
        return False
