"""
Technology : SQLAlchemy 2.0 (Database configuration and session management)
File       : database/config.py
Purpose    : Configure the standalone database connection (SQLite by default, or MySQL/PostgreSQL via DATABASE_URL).
"""

from contextlib import contextmanager
import os
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "emotion_detection.db"

_engine = None
_engine_url = None
_session_factory = None
_initialized_url = None


def _load_env_file():
    """Load KEY=VALUE pairs from project .env into os.environ without overriding."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _normalize_db_url(url):
    """Select the available PostgreSQL dialect driver (psycopg v3 or psycopg2) automatically."""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        try:
            import psycopg  # noqa: F401
            return "postgresql+psycopg://" + url[len("postgresql://"):]
        except ImportError:
            pass
        try:
            import psycopg2  # noqa: F401
            return "postgresql+psycopg2://" + url[len("postgresql://"):]
        except ImportError:
            pass
    return url


def get_database_url():
    """Return DATABASE_URL from the environment (or .env), defaulting to local SQLite."""
    if not os.environ.get("DATABASE_URL", "").strip():
        _load_env_file()
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        return _normalize_db_url(url)
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def _ensure_sqlite_dir(url):
    """Create the parent directory for a file-based SQLite database if needed."""
    if not url.startswith("sqlite:///"):
        return
    raw_path = url[len("sqlite:///"):]
    if not raw_path or raw_path == ":memory:":
        return
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


def get_engine():
    """Create (or return the cached) SQLAlchemy engine for the current DATABASE_URL."""
    global _engine, _engine_url, _session_factory
    url = get_database_url()
    if _engine is None or _engine_url != url:
        if _engine is not None:
            _engine.dispose()
        _ensure_sqlite_dir(url)
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
        _engine_url = url
        _session_factory = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def get_session_factory():
    """Return the SQLAlchemy sessionmaker bound to the active engine."""
    get_engine()
    return _session_factory


@contextmanager
def get_session():
    """Provide a transactional database session and always close it afterward."""
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db():
    """Create all database tables if they do not exist yet."""
    global _initialized_url
    from database.models import Base

    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    _initialized_url = _engine_url
    return engine


def ensure_db_ready():
    """Ensure tables exist for the current DATABASE_URL (safe for repeated calls)."""
    if _initialized_url != get_database_url():
        init_db()


def check_db_connection():
    """Return True if a simple query succeeds against the configured database."""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def reset_engine():
    """Dispose the cached engine and session factory (used in tests)."""
    global _engine, _engine_url, _session_factory, _initialized_url
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _engine_url = None
    _session_factory = None
    _initialized_url = None
