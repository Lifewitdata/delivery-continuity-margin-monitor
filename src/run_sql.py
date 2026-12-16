"""Execute sql/analysis_queries.sql on SQLite over the generated CSVs."""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run_all():
    con = sqlite3.connect(":memory:")
    for table in ["employees", "employee_month", "projects", "project_month"]:
        pd.read_csv(ROOT / f"data/{table}.csv").to_sql(table, con, index=False)
    sql = (ROOT / "sql/analysis_queries.sql").read_text(encoding="utf-8")
    statements = [s.strip() for s in sql.split(";") if "SELECT" in s.upper()]
    results = []
    for i, stmt in enumerate(statements, 1):
        df = pd.read_sql(stmt, con)
        results.append(df)
        print(f"\n--- Query {i}: {len(df)} rows ---")
        print(df.head(8).to_string(index=False))
    return results


if __name__ == "__main__":
    results = run_all()
    assert len(results) == 8
    print("\nAll 8 SQL queries executed OK")
