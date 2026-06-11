"""
database/models.py
==================
Modelos do banco de dados (ORM SQLAlchemy).

Tabelas criadas:
    - analyses: cada análise emocional realizada
    - sessions: agrupamento de análises por sessão
    - model_versions: histórico de versões do modelo treinado
    - training_runs: histórico de treinamentos realizados

Compatível com SQLite (desenvolvimento) e PostgreSQL (produção/Laravel).
"""

from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float, Boolean,
    DateTime, Text, JSON, ForeignKey, Index
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship

Base = declarative_base()


class Session(Base):
    """
    Representa uma sessão de análise (ex: uma consulta psicológica,
    uma entrevista, ou uma sessão de testes).
    """
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_uuid = Column(String(36), unique=True, nullable=False, index=True)
    label = Column(String(255), nullable=True)          # Ex: "Consulta - Paciente X"
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    metadata_ = Column("metadata", JSON, nullable=True) # Dados extras da sessão
    is_active = Column(Boolean, default=True)

    # Relacionamento com análises
    analyses = relationship("Analysis", back_populates="session",
                            cascade="all, delete-orphan")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "session_uuid": self.session_uuid,
            "label": self.label,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "analyses_count": len(self.analyses) if self.analyses else 0,
        }


class Analysis(Base):
    """
    Resultado de uma análise emocional individual.
    Cada arquivo de áudio processado gera um registro aqui.
    """
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    analysis_uuid = Column(String(36), unique=True, nullable=False, index=True)

    # Referência à sessão (opcional)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=True)
    session = relationship("Session", back_populates="analyses")

    # Dados de entrada
    source_type = Column(String(20), nullable=False)    # "file" | "microphone" | "api"
    file_name = Column(String(255), nullable=True)      # Nome do arquivo original
    file_size_bytes = Column(Integer, nullable=True)
    audio_duration_seconds = Column(Float, nullable=True)

    # Resultado da análise
    detected_emotion = Column(String(50), nullable=False)
    detected_emotion_pt = Column(String(50), nullable=True)
    confidence = Column(Float, nullable=False)          # 0.0 a 1.0
    is_reliable = Column(Boolean, default=True)         # confidence >= 0.5

    # Distribuição completa de probabilidades (JSON)
    emotion_distribution = Column(JSON, nullable=False)

    # Metadados do processamento
    model_version = Column(String(50), nullable=True)
    processing_time_ms = Column(Float, nullable=True)
    sample_rate = Column(Integer, nullable=True)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    # Índices para queries da API Laravel
    __table_args__ = (
        Index("idx_emotion_created", "detected_emotion", "created_at"),
        Index("idx_session_created", "session_id", "created_at"),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "analysis_uuid": self.analysis_uuid,
            "session_id": self.session_id,
            "source_type": self.source_type,
            "file_name": self.file_name,
            "audio_duration_seconds": self.audio_duration_seconds,
            "detected_emotion": self.detected_emotion,
            "detected_emotion_pt": self.detected_emotion_pt,
            "confidence": self.confidence,
            "confidence_pct": round(self.confidence * 100, 1),
            "is_reliable": self.is_reliable,
            "emotion_distribution": self.emotion_distribution,
            "model_version": self.model_version,
            "processing_time_ms": self.processing_time_ms,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ModelVersion(Base):
    """
    Registra as versões do modelo treinado.
    Permite rastrear qual modelo foi usado em cada análise.
    """
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    version_tag = Column(String(50), unique=True, nullable=False)  # Ex: "v1.0.0"
    model_path = Column(String(500), nullable=False)
    is_active = Column(Boolean, default=False)

    # Métricas de desempenho
    accuracy = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    training_samples = Column(Integer, nullable=True)
    test_samples = Column(Integer, nullable=True)

    # Configuração usada no treino
    model_config = Column(JSON, nullable=True)
    emotions_supported = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    notes = Column(Text, nullable=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "version_tag": self.version_tag,
            "is_active": self.is_active,
            "accuracy": self.accuracy,
            "f1_score": self.f1_score,
            "emotions_supported": self.emotions_supported,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class TrainingRun(Base):
    """
    Histórico completo de cada execução de treinamento.
    Útil para comparar experimentos e reproduzir resultados.
    """
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_uuid = Column(String(36), unique=True, nullable=False)
    status = Column(String(20), default="running")   # running|completed|failed

    # Configurações usadas
    training_config = Column(JSON, nullable=True)
    model_config = Column(JSON, nullable=True)
    features_config = Column(JSON, nullable=True)
    augmentation_enabled = Column(Boolean, default=True)

    # Resultados
    final_accuracy = Column(Float, nullable=True)
    final_val_accuracy = Column(Float, nullable=True)
    final_loss = Column(Float, nullable=True)
    final_val_loss = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    epochs_completed = Column(Integer, nullable=True)
    training_samples = Column(Integer, nullable=True)

    # Timestamps
    started_at = Column(DateTime, default=datetime.utcnow)
    finished_at = Column(DateTime, nullable=True)
    duration_minutes = Column(Float, nullable=True)

    error_message = Column(Text, nullable=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "run_uuid": self.run_uuid,
            "status": self.status,
            "final_accuracy": self.final_accuracy,
            "f1_score": self.f1_score,
            "epochs_completed": self.epochs_completed,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
        }
