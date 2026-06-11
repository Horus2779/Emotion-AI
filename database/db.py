"""
database/db.py
==============
Configuração e gerenciamento da conexão com o banco de dados.
Usa SQLAlchemy como ORM.

Suporta:
    - SQLite   (padrão para desenvolvimento — sem instalação de servidor)
    - PostgreSQL (recomendado para produção e integração com Laravel)

Para trocar de banco: altere DATABASE_URL no arquivo .env
"""

import logging
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool
from contextlib import contextmanager

from config.settings import DATABASE_URL
from database.models import Base

logger = logging.getLogger(__name__)


def _create_engine():
    """Cria engine SQLAlchemy adequada ao banco configurado."""
    is_sqlite = DATABASE_URL.startswith("sqlite")

    if is_sqlite:
        engine = create_engine(
            DATABASE_URL,
            connect_args={"check_same_thread": False},  # Necessário para Flask
            poolclass=StaticPool,
            echo=False,  # Mude para True para ver SQL gerado (debug)
        )

        # Ativa WAL mode no SQLite para melhor performance com múltiplas conexões
        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    else:
        engine = create_engine(
            DATABASE_URL,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,  # Verifica conexão antes de usar
            echo=False,
        )

    return engine


engine = _create_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def create_tables():
    """Cria todas as tabelas no banco de dados."""
    Base.metadata.create_all(bind=engine)
    logger.info(f"Tabelas criadas/verificadas no banco: {DATABASE_URL}")


def drop_tables():
    """Remove todas as tabelas (CUIDADO: apaga todos os dados)."""
    Base.metadata.drop_all(bind=engine)
    logger.warning("Todas as tabelas foram removidas do banco de dados.")


@contextmanager
def get_db():
    """
    Context manager para sessões do banco de dados.
    Garante commit no sucesso e rollback em caso de erro.

    Uso:
        with get_db() as db:
            db.add(analysis)
    """
    db: Session = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Erro na transação do banco: {e}")
        raise
    finally:
        db.close()


def get_db_session() -> Session:
    """
    Retorna uma sessão para uso em Flask (com gerenciamento manual).
    Use get_db() (context manager) sempre que possível.
    """
    return SessionLocal()


def check_connection() -> bool:
    """Verifica se a conexão com o banco está funcionando."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Conexão com banco de dados: OK")
        return True
    except Exception as e:
        logger.error(f"Falha na conexão com banco: {e}")
        return False
