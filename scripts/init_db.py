"""CLI script to initialize IntelliGuard PostgreSQL tables.

Reads credentials strictly from environment variables or a local ``.env`` file.

Usage:
    python scripts/init_db.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.connection import Base, DatabaseManager


def main() -> int:
    db = DatabaseManager()
    if not db.initialize(create_tables=False):
        print(f"[ERROR] {db.init_error}")
        return 1

    if not db.check_connection():
        print("[ERROR] Configured database is unreachable. Verify PostgreSQL is running and credentials in .env are valid.")
        db.dispose()
        return 1

    db.create_tables()
    table_names = sorted(Base.metadata.tables.keys())
    print("PostgreSQL tables initialized successfully:")
    for name in table_names:
        print(f"  - {name}")
    db.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
