#!/usr/bin/env python
# upload_parquet_v2_sqlalchemy.py

import os
import io
import csv
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# ----------------- Config -----------------
load_dotenv()
BASE_DIR   = Path("/home/lucas/Projetos/Projeto_Clickbus/data/processed")
PARQUET_V2 = BASE_DIR / "purchases_enriched_v2.parquet"

USER   = os.getenv("POSTGRES_USER", "postgres")
PWD    = os.getenv("POSTGRES_PASSWORD", "")
HOST   = os.getenv("POSTGRES_HOST", "localhost")
PORT   = os.getenv("POSTGRES_PORT", "5432")
DB     = os.getenv("POSTGRES_DB", "postgres")
SCHEMA = os.getenv("POSTGRES_SCHEMA", "public")
TABLE  = os.getenv("POSTGRES_TABLE",  "stg_purchases_enriched_v2")

# Supabase self-hosted geralmente sem TLS:
ENGINE_URL = f"postgresql+psycopg2://{USER}:{PWD}@{HOST}:{PORT}/{DB}?sslmode=disable"
engine = create_engine(ENGINE_URL, pool_pre_ping=True)

BATCH_ROWS = int(os.getenv("BATCH_ROWS", "200000"))  # ajuste conforme RAM/IO

# ------------- Helpers -------------
def arrow_to_pg_type(field: pa.Field) -> str:
    t = field.type
    if pa.types.is_int64(t):     return "BIGINT"
    if pa.types.is_int32(t):     return "INTEGER"
    if pa.types.is_int16(t):     return "SMALLINT"
    if pa.types.is_int8(t):      return "SMALLINT"
    if pa.types.is_float64(t):   return "DOUBLE PRECISION"
    if pa.types.is_float32(t):   return "REAL"
    if pa.types.is_boolean(t):   return "BOOLEAN"
    if pa.types.is_timestamp(t): return "TIMESTAMP"
    if pa.types.is_time64(t) or pa.types.is_time32(t): return "TIME"
    if pa.types.is_date32(t) or pa.types.is_date64(t): return "DATE"
    # strings e dicionários → TEXT
    return "TEXT"

def ensure_table(conn, schema: str, table: str, schema_arrow: pa.Schema):
    cols_sql = []
    for f in schema_arrow:
        pg_type = arrow_to_pg_type(f)
        colname = f.name.lower()
        cols_sql.append(f'"{colname}" {pg_type}')
    ddl = f"""
    DROP TABLE IF EXISTS "{schema}"."{table}" CASCADE;
    CREATE TABLE "{schema}"."{table}" (
        {', '.join(cols_sql)}
    );
    """
    conn.execute(text(ddl))

# mapeia Arrow integer -> Pandas nullable integer correto
def _pandas_nullable_int_dtype(arrow_type) -> str | None:
    if pa.types.is_int8(arrow_type):   return "Int8"
    if pa.types.is_int16(arrow_type):  return "Int16"
    if pa.types.is_int32(arrow_type):  return "Int32"
    if pa.types.is_int64(arrow_type):  return "Int64"
    return None

def copy_batches(conn, schema: str, table: str, pf: pq. ParquetFile, batch_rows: int):
    """
    Usa COPY FROM STDIN convertendo cada batch para CSV em memória.
    - Converte dicionários → string
    - Força colunas inteiras para dtypes Pandas 'Int8/16/32/64' (nullable), evitando "6.0" em SMALLINT/INTEGER/BIGINT
    """
    # pega a conexão psycopg2 crua por trás do SQLAlchemy 2.x
    try:
        raw = conn.connection.driver_connection
    except AttributeError:
        raw = conn.connection.connection

    total = 0
    with raw.cursor() as cur:
        copy_sql = (
            f'COPY "{schema}"."{table}" FROM STDIN '
            f"(FORMAT CSV, DELIMITER ',', NULL '', QUOTE '\"', ESCAPE '\"')"
        )

        for batch in pf.iter_batches(batch_size=batch_rows):
            tbl = pa.Table.from_batches([batch])

            # dicionários -> strings (para evitar erros em TEXT)
            if any(pa.types.is_dictionary(f.type) for f in tbl.schema):
                tbl = tbl.cast(pa.schema([
                    pa.field(f.name, pa.string()) if pa.types.is_dictionary(f.type) else f
                    for f in tbl.schema
                ]))

            # Para controle fino de tipos no CSV, usamos Pandas
            df_chunk = tbl.to_pandas(types_mapper=None)
            df_chunk.columns = [c.lower() for c in df_chunk.columns]

            # Forçar tipos inteiros a serem nullable-int do Pandas (evita "6.0")
            # Usamos o schema do batch (tbl.schema) para decidir
            for f in tbl.schema:
                col = f.name.lower()
                if col not in df_chunk.columns:
                    continue
                targ = _pandas_nullable_int_dtype(f.type)
                if targ is not None:
                    # Coerciona para número (inteiro) mantendo NaN -> <NA>
                    # (valores já devem ser inteiros; se vierem como 6.0 serão bem convertidos)
                    df_chunk[col] = pd.to_numeric(df_chunk[col], errors="coerce").astype(targ)

            # Escreve CSV em memória
            buf = io.StringIO()
            # na_rep="" faz Postgres interpretar NULL corretamente
            df_chunk.to_csv(buf, index=False, header=False, na_rep="", quoting=csv.QUOTE_MINIMAL)
            buf.seek(0)

            # COPY
            cur.copy_expert(copy_sql, buf)
            total += len(df_chunk)

    raw.commit()
    return total

# ------------- Main -------------
def main():
    if not PARQUET_V2.exists():
        raise FileNotFoundError(f"Parquet não encontrado: {PARQUET_V2}")

    pf = pq.ParquetFile(str(PARQUET_V2))
    schema_arrow = pf.schema_arrow

    with engine.begin() as conn:
        ensure_table(conn, SCHEMA, TABLE, schema_arrow)
        print(f"✅ Tabela {SCHEMA}.{TABLE} criada.")

        inserted = copy_batches(conn, SCHEMA, TABLE, pf, BATCH_ROWS)
        print(f"✅ {inserted:,} linhas inseridas em {SCHEMA}.{TABLE}")

    # Sanity check
    with engine.connect() as con:
        n = con.execute(text(f'SELECT COUNT(*) FROM "{SCHEMA}"."{TABLE}";')).scalar()
        print(f"🔎 Contagem na tabela: {n:,}")

if __name__ == "__main__":
    print("Conectando em:", ENGINE_URL.replace(PWD, "******"))
    main()
