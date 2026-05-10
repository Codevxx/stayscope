"""
DuckDB connection helper.

Open a single read-only connection at module load. Tools call get_conn() to
reuse it. We deliberately use read-only — no agent should ever mutate the
data plane.
"""
from pathlib import Path
import duckdb

_DB_PATH = Path(__file__).resolve().parent.parent.parent / "stayscope.duckdb"
_conn: duckdb.DuckDBPyConnection | None = None


def get_conn() -> duckdb.DuckDBPyConnection:
    global _conn
    if _conn is None:
        if not _DB_PATH.exists():
            raise FileNotFoundError(
                f"DuckDB not found at {_DB_PATH}. Run scripts/load_duckdb.py."
            )
        _conn = duckdb.connect(str(_DB_PATH), read_only=True)
    return _conn
