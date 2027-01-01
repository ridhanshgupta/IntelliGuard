"""Pytest suite covering security, environment configuration, and static checks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.config.settings import get_settings
from src.database.connection import DatabaseConfigError, build_database_url


def test_settings_reads_runtime_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_settings() must reflect environment variables set at runtime."""
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.setenv("RISK_LOW_UPPER", "25.0")
    monkeypatch.setenv("RISK_HIGH_LOWER", "75.0")
    monkeypatch.setenv("DEFAULT_SHAP_TOP_N", "7")

    cfg = get_settings()
    assert cfg.app_env == "staging"
    assert cfg.risk_low_upper == 25.0
    assert cfg.risk_high_lower == 75.0
    assert cfg.default_shap_top_n == 7


def test_database_url_rejects_missing_and_bad_port() -> None:
    with pytest.raises(DatabaseConfigError):
        build_database_url(env={})

    with pytest.raises(DatabaseConfigError):
        build_database_url(
            env={
                "POSTGRES_HOST": "localhost",
                "POSTGRES_PORT": "not-a-number",
                "POSTGRES_DB": "intelliguard",
                "POSTGRES_USER": "postgres",
                "POSTGRES_PASSWORD": "placeholder-value",
            }
        )


def test_database_url_direct_env_var_overrides_parts() -> None:
    url = build_database_url(
        env={
            "DATABASE_URL": "postgresql+psycopg2://user:pass@host:5432/db",
            "POSTGRES_HOST": "ignored",
        }
    )
    assert url == "postgresql+psycopg2://user:pass@host:5432/db"


def test_no_hardcoded_secrets_in_source_and_scripts() -> None:
    patterns = [
        re.compile(r"password\s*=\s*['\"][^'\"]+['\"]", re.IGNORECASE),
        re.compile(r"api[_-]?key\s*=\s*['\"][^'\"]+['\"]", re.IGNORECASE),
        re.compile(r"secret\s*=\s*['\"][^'\"]+['\"]", re.IGNORECASE),
        re.compile(r"postgresql://[^:\s]+:[^@\s]+@", re.IGNORECASE),
    ]
    roots = [Path("src"), Path("scripts")]
    offenders: list[str] = []
    for root in roots:
        for py_file in root.rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            for pat in patterns:
                for match in pat.finditer(text):
                    offenders.append(f"{py_file}: {match.group(0)}")
    assert offenders == [], f"Potential hardcoded secrets found: {offenders}"


def test_gitignore_protects_env_data_and_models() -> None:
    gitignore = Path(".gitignore").read_text(encoding="utf-8")
    for required_rule in [".env", "data/raw/*", "models/*", "*.joblib", "*.csv"]:
        assert required_rule in gitignore, f"Missing .gitignore rule: {required_rule}"


def test_env_example_contains_no_real_password() -> None:
    content = Path(".env.example").read_text(encoding="utf-8")
    assert "POSTGRES_PASSWORD=\n" in content or content.strip().endswith("POSTGRES_PASSWORD=")
    assert "DATABASE_URL=\n" in content or content.strip().endswith("DATABASE_URL=")
