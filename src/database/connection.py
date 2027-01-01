"""Environment-driven PostgreSQL connection handling with SQLAlchemy 2.0.

Security invariant
------------------
Credentials are read strictly from environment variables (or ``.env`` via
``python-dotenv``). No passwords, tokens, or API keys are ever hardcoded.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Iterator

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)

# Load variables from local .env if present (never overrides existing env vars)
load_dotenv(override=False)


class DatabaseConfigError(RuntimeError):
    """Raised when required PostgreSQL environment variables are missing."""


class Base(DeclarativeBase):
    """Declarative base class for all IntelliGuard SQLAlchemy ORM models."""


def build_database_url(env: dict[str, str] | None = None) -> URL | str:
    """Resolve database URL from ``DATABASE_URL`` or ``POSTGRES_*`` env vars.

    Raises ``DatabaseConfigError`` when credentials are missing so the app
    never falls back to hardcoded passwords.
    """
    source = env if env is not None else os.environ

    direct_url = source.get("DATABASE_URL", "").strip()
    if direct_url:
        return direct_url

    host = source.get("POSTGRES_HOST", "").strip()
    port_raw = source.get("POSTGRES_PORT", "5432").strip()
    database = source.get("POSTGRES_DB", "").strip()
    username = source.get("POSTGRES_USER", "").strip()
    password = source.get("POSTGRES_PASSWORD", "")

    missing = [
        name
        for name, value in [
            ("POSTGRES_HOST", host),
            ("POSTGRES_DB", database),
            ("POSTGRES_USER", username),
            ("POSTGRES_PASSWORD", password),
        ]
        if not value
    ]
    if missing:
        raise DatabaseConfigError(
            "Database is not configured. Set DATABASE_URL or all of: "
            + ", ".join(missing)
            + " in your environment or .env file."
        )

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise DatabaseConfigError(f"Invalid POSTGRES_PORT value: {port_raw!r}") from exc

    return URL.create(
        drivername="postgresql+psycopg2",
        username=username,
        password=password,
        host=host,
        port=port,
        database=database,
    )


def create_db_engine(database_url: URL | str | None = None) -> Engine:
    """Create a configured SQLAlchemy ``Engine`` with health pre-ping."""
    resolved_url = database_url if database_url is not None else build_database_url()
    url_str = str(resolved_url)

    engine_kwargs: dict = {
        "pool_pre_ping": True,
        "future": True,
    }
    if not url_str.startswith("sqlite"):
        engine_kwargs.update(
            {
                "pool_size": int(os.getenv("DB_POOL_SIZE", "5")),
                "max_overflow": int(os.getenv("DB_MAX_OVERFLOW", "10")),
                "pool_recycle": int(os.getenv("DB_POOL_RECYCLE_SECONDS", "1800")),
            }
        )
    else:
        engine_kwargs["connect_args"] = {"check_same_thread": False}

    return create_engine(resolved_url, **engine_kwargs)


class DatabaseManager:
    """Encapsulates SQLAlchemy engine, session factory, and health checks."""

    def __init__(self, database_url: URL | str | None = None) -> None:
        self.engine: Engine | None = None
        self.session_factory: sessionmaker[Session] | None = None
        self.configured: bool = False
        self.init_error: str | None = None
        self._explicit_url = database_url

    def initialize(self, create_tables: bool = False) -> bool:
        """Attempt to build engine from environment; returns True if ready."""
        self.init_error = None
        try:
            url = (
                self._explicit_url
                if self._explicit_url is not None
                else build_database_url()
            )
            self.engine = create_db_engine(url)
            self.session_factory = sessionmaker(
                bind=self.engine,
                autoflush=False,
                autocommit=False,
                expire_on_commit=False,
                future=True,
            )
            self.configured = True
            if create_tables:
                self.create_tables()
            return True
        except DatabaseConfigError as cfg_exc:
            self.engine = None
            self.session_factory = None
            self.configured = False
            self.init_error = str(cfg_exc)
            logger.info("Database not configured: %s", cfg_exc)
            return False
        except Exception as exc:
            self.engine = None
            self.session_factory = None
            self.configured = False
            self.init_error = str(exc)
            logger.warning("Database initialization failed: %s", exc)
            return False

    def create_tables(self) -> None:
        """Create ORM tables if they do not already exist."""
        if self.engine is None:
            raise DatabaseConfigError("Database engine is not initialized.")
        # Import models to guarantee metadata registration
        from src.database import models  # noqa: F401

        Base.metadata.create_all(bind=self.engine)

    def check_connection(self) -> bool:
        """Execute a lightweight ``SELECT 1`` ping against the database."""
        if self.engine is None:
            return False
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except SQLAlchemyError as exc:
            logger.warning("Database health ping failed: %s", exc)
            return False

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Provide a transactional SQLAlchemy session with rollback safety."""
        if self.session_factory is None:
            raise DatabaseConfigError(
                self.init_error or "Database session factory is not initialized."
            )
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def get_session(self) -> Iterator[Session]:
        """FastAPI dependency yielding a scoped SQLAlchemy session."""
        if self.session_factory is None:
            raise DatabaseConfigError(
                self.init_error or "Database session factory is not initialized."
            )
        session = self.session_factory()
        try:
            yield session
        finally:
            session.close()

    def dispose(self) -> None:
        """Dispose connection pool cleanly on application shutdown."""
        if self.engine is not None:
            self.engine.dispose()
