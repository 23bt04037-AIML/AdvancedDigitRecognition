"""SQLAlchemy ORM models for all database tables."""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON, Boolean
from sqlalchemy.sql import func
from backend.database.db import Base


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id                = Column(Integer, primary_key=True, index=True)
    session_id        = Column(String(64), index=True, nullable=False)
    input_type        = Column(String(20), nullable=False)   # 'canvas' | 'upload'
    image_path        = Column(String(512), nullable=True)
    model_used        = Column(String(50), nullable=False)
    predicted_digit   = Column(Integer, nullable=False)
    confidence        = Column(Float, nullable=False)
    top3_predictions  = Column(JSON, nullable=True)
    all_probabilities = Column(JSON, nullable=True)
    gradcam_path      = Column(String(512), nullable=True)
    lime_path         = Column(String(512), nullable=True)
    saliency_path     = Column(String(512), nullable=True)
    processing_time_ms= Column(Float, nullable=True)
    is_correct        = Column(Boolean, nullable=True)       # user feedback
    true_label        = Column(Integer, nullable=True)
    created_at        = Column(DateTime(timezone=True), server_default=func.now())


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id          = Column(Integer, primary_key=True, index=True)
    action      = Column(String(100), nullable=False)
    entity_type = Column(String(50), nullable=True)
    entity_id   = Column(Integer, nullable=True)
    user_agent  = Column(String(512), nullable=True)
    ip_address  = Column(String(45), nullable=True)
    details     = Column(JSON, nullable=True)
    created_at  = Column(DateTime(timezone=True), server_default=func.now())


class RuntimeLog(Base):
    __tablename__ = "runtime_logs"

    id         = Column(Integer, primary_key=True, index=True)
    level      = Column(String(10), nullable=False)   # INFO | WARNING | ERROR
    module     = Column(String(100), nullable=False)
    message    = Column(Text, nullable=False)
    extra      = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ModelMetrics(Base):
    __tablename__ = "model_metrics"

    id                      = Column(Integer, primary_key=True, index=True)
    model_name              = Column(String(50), unique=True, nullable=False)
    accuracy                = Column(Float, nullable=True)
    precision_score         = Column(Float, nullable=True)
    recall_score            = Column(Float, nullable=True)
    f1_score                = Column(Float, nullable=True)
    auc_roc                 = Column(Float, nullable=True)
    confusion_matrix        = Column(JSON, nullable=True)
    training_epochs         = Column(Integer, nullable=True)
    training_time_seconds   = Column(Float, nullable=True)
    parameters              = Column(Integer, nullable=True)
    created_at              = Column(DateTime(timezone=True), server_default=func.now())
    updated_at              = Column(DateTime(timezone=True), onupdate=func.now())
