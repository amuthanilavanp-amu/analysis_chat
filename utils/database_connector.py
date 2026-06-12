"""
InsightForge AI - Database Connector Module.

Provides a unified interface for connecting to MySQL, PostgreSQL, and SQLite
databases via SQLAlchemy.  Supports table listing, schema inspection, safe
query execution, and creating in-memory SQLite databases from DataFrames.

Author: Joshua Amuthanilavan
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from .security import validate_sql_query


# ---------------------------------------------------------------------------
# Engine Creation
# ---------------------------------------------------------------------------


def create_engine_from_params(
    db_type: str,
    host: str = "localhost",
    port: Optional[int] = None,
    user: str = "",
    password: str = "",
    database: str = "",
) -> Engine:
    """Create a SQLAlchemy engine from connection parameters.

    Supported ``db_type`` values: ``'mysql'``, ``'postgresql'``, ``'sqlite'``.

    Args:
        db_type: Database type (mysql, postgresql, sqlite).
        host: Database host address.
        port: Database port (defaults per db_type if not provided).
        user: Database username.
        password: Database password.
        database: Database name (or file path for SQLite).

    Returns:
        A SQLAlchemy ``Engine`` instance.

    Raises:
        ValueError: If *db_type* is not supported.
        SQLAlchemyError: If the connection cannot be established.
    """
    db_type = db_type.strip().lower()

    default_ports = {
        "mysql": 3306,
        "postgresql": 5432,
    }

    if db_type == "sqlite":
        # database param is the file path; `:memory:` for in-memory
        db_path = database if database else ":memory:"
        url = f"sqlite:///{db_path}"

    elif db_type == "mysql":
        port = port or default_ports["mysql"]
        url = (
            f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
            "?charset=utf8mb4"
        )

    elif db_type in ("postgresql", "postgres"):
        port = port or default_ports["postgresql"]
        url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"

    else:
        raise ValueError(
            f"Unsupported database type '{db_type}'. "
            "Choose from: mysql, postgresql, sqlite."
        )

    engine = create_engine(url, pool_pre_ping=True, pool_recycle=3600)

    # Quick connectivity check
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise SQLAlchemyError(
            f"Failed to connect to {db_type} database at {host}:{port}. "
            f"Error: {exc}"
        ) from exc

    return engine


# ---------------------------------------------------------------------------
# Table Listing
# ---------------------------------------------------------------------------


def get_tables(engine: Engine) -> List[str]:
    """List all user tables in the connected database.

    Args:
        engine: A SQLAlchemy ``Engine`` instance.

    Returns:
        A sorted list of table names.
    """
    try:
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        return sorted(tables)
    except SQLAlchemyError as exc:
        raise SQLAlchemyError(f"Could not list tables: {exc}") from exc


# ---------------------------------------------------------------------------
# Schema Inspection
# ---------------------------------------------------------------------------


def get_table_schema(engine: Engine, table_name: str) -> List[dict]:
    """Retrieve the schema (columns) of a specific table.

    Args:
        engine: A SQLAlchemy ``Engine`` instance.
        table_name: Name of the table to inspect.

    Returns:
        A list of dicts, each with keys:
        ``name``, ``type``, ``nullable``, ``primary_key``, ``default``.
    """
    try:
        inspector = inspect(engine)
        columns = inspector.get_columns(table_name)
        pk_info = inspector.get_pk_constraint(table_name)
        pk_columns = set(pk_info.get("constrained_columns", []))

        schema: List[dict] = []
        for col in columns:
            schema.append(
                {
                    "name": col["name"],
                    "type": str(col["type"]),
                    "nullable": col.get("nullable", True),
                    "primary_key": col["name"] in pk_columns,
                    "default": str(col.get("default")) if col.get("default") else None,
                }
            )

        return schema

    except SQLAlchemyError as exc:
        raise SQLAlchemyError(
            f"Could not retrieve schema for table '{table_name}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------


def load_table(engine: Engine, table_name: str) -> pd.DataFrame:
    """Load the full contents of a table into a DataFrame.

    Args:
        engine: A SQLAlchemy ``Engine`` instance.
        table_name: Name of the table to load.

    Returns:
        A pandas DataFrame with all rows from the table.
    """
    try:
        with engine.connect() as conn:
            df = pd.read_sql_table(table_name, conn)
        return df
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load table '{table_name}': {exc}"
        ) from exc


def execute_query(engine: Engine, query: str) -> pd.DataFrame:
    """Execute a validated SELECT query and return results as a DataFrame.

    The query is first checked by ``validate_sql_query`` to block any
    DDL / DML operations.

    Args:
        engine: A SQLAlchemy ``Engine`` instance.
        query: A SQL SELECT query string.

    Returns:
        A pandas DataFrame with the query results.

    Raises:
        ValueError: If the query fails validation.
        RuntimeError: If query execution fails.
    """
    is_valid, message = validate_sql_query(query)
    if not is_valid:
        raise ValueError(f"Query blocked: {message}")

    try:
        with engine.connect() as conn:
            df = pd.read_sql(text(query), conn)
        return df
    except SQLAlchemyError as exc:
        raise RuntimeError(f"Query execution failed: {exc}") from exc


# ---------------------------------------------------------------------------
# In-memory SQLite from DataFrame
# ---------------------------------------------------------------------------


def create_sqlite_from_df(
    df: pd.DataFrame, table_name: str = "data"
) -> Engine:
    """Create an in-memory SQLite database from a DataFrame.

    This is useful for running SQL queries against uploaded file data.

    Args:
        df: The DataFrame to load into SQLite.
        table_name: The name of the table to create (default ``'data'``).

    Returns:
        A SQLAlchemy ``Engine`` connected to the in-memory database.
    """
    engine = create_engine("sqlite://", echo=False)

    try:
        df.to_sql(table_name, engine, index=False, if_exists="replace")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to create in-memory SQLite table '{table_name}': {exc}"
        ) from exc

    return engine
