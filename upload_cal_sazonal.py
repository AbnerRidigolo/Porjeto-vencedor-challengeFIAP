# upload_cal_sazonal.py
import os, io
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import pyarrow.parquet as pq

# ================== CONFIG ==================
DATA_PROCESSED = Path("/home/lucas/Projetos/Projeto_Clickbus/data/processed")
PARQUET_CAL    = DATA_PROCESSED / "cal_sazonal.parquet"

SCHEMA = "public"
TABLE  = "cal_sazonal"
STAGE  = f"{TABLE}_staging"
# ============================================

def _engine_from_env():
    load_dotenv()
    user = os.getenv("POSTGRES_USER")
    pwd  = os.getenv("POSTGRES_PASSWORD")
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT", "5432")
    db   = os.getenv("POSTGRES_DB")
    if not all([user, pwd, host, db]):
        raise RuntimeError("Faltam variáveis no .env (POSTGRES_*).")
    return create_engine(
        f"postgresql+psycopg2://{user}:{pwd}@{host}:{port}/{db}?sslmode=disable",
        pool_pre_ping=True
    )

def _copy_dataframe(conn_raw, df: pd.DataFrame, table_fullname: str, cols: list[str]):
    buf = io.StringIO()
    df = df.replace({np.nan: None})
    df.to_csv(buf, index=False, header=False, na_rep="")
    buf.seek(0)
    cur = conn_raw.cursor()
    cur.copy_expert(
        f"""COPY {table_fullname} ({", ".join(cols)})
            FROM STDIN WITH (FORMAT CSV, NULL '')""",
        buf
    )
    conn_raw.commit()
    cur.close()

def _read_parquet_in_chunks(parquet_path: Path):
    pf = pq.ParquetFile(parquet_path)
    for i in range(pf.num_row_groups):
        table = pf.read_row_group(i)
        try:
            yield table.to_pandas(use_pandas_metadata=True)
        except TypeError:
            yield table.to_pandas()

def infer_cal_columns(cal: pd.DataFrame) -> list[str]:
    ordered = ["data", "estacao_ano"]
    ordered += sorted([c for c in cal.columns if c.startswith("feriado_")])
    ordered += sorted([c for c in cal.columns if c.startswith("temporada_")])
    ordered += sorted([c for c in cal.columns if c.startswith("flag_")])
    return ordered

def cast_calendar(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if "data" not in df.columns:
        raise RuntimeError("[cal_sazonal] coluna 'data' ausente no Parquet.")
    cols = infer_cal_columns(df)

    df["data"] = pd.to_datetime(df["data"], errors="coerce").dt.date
    if "estacao_ano" in df.columns:
        df["estacao_ano"] = df["estacao_ano"].astype("string")
    if "feriado_nome" in df.columns:
        df["feriado_nome"] = df["feriado_nome"].astype("string")

    for c in [c for c in cols if c.startswith(("feriado_","temporada_","flag_"))]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int16")

    return df.reindex(columns=cols), cols

DDL = f"""
CREATE TABLE IF NOT EXISTS {SCHEMA}.{TABLE} (
    data DATE PRIMARY KEY,
    estacao_ano TEXT
);
"""

UPSERT_TMPL = """
INSERT INTO {schema}.{table} ({cols})
SELECT {cols} FROM {schema}.{stage}
ON CONFLICT (data) DO UPDATE SET
{updates}
"""

def ensure_columns(con, cols: list[str]):
    for c in cols:
        if c == "data":
            continue
        if c == "estacao_ano":
            con.execute(text(f"ALTER TABLE {SCHEMA}.{TABLE} ADD COLUMN IF NOT EXISTS estacao_ano TEXT;"))
        else:
            con.execute(text(f"ALTER TABLE {SCHEMA}.{TABLE} ADD COLUMN IF NOT EXISTS {c} SMALLINT;"))

def main():
    if not PARQUET_CAL.exists():
        raise FileNotFoundError(f"Parquet não encontrado: {PARQUET_CAL}")

    engine = _engine_from_env()

    with engine.begin() as con:
        con.execute(text(DDL))
        con.execute(text(f"DROP TABLE IF EXISTS {SCHEMA}.{STAGE};"))
        con.execute(text(f"CREATE TABLE {SCHEMA}.{STAGE} (LIKE {SCHEMA}.{TABLE} INCLUDING ALL);"))

    total = 0
    cols_for_copy = None

    for chunk in _read_parquet_in_chunks(PARQUET_CAL):
        chunk, cols = cast_calendar(chunk)
        with engine.begin() as con:
            ensure_columns(con, cols)
            # staging também precisa das novas colunas
            ensure_columns(con, cols)

        cols_for_copy = cols_for_copy or cols
        raw = engine.raw_connection()
        try:
            _copy_dataframe(raw, chunk[cols_for_copy], f"{SCHEMA}.{STAGE}", cols_for_copy)
        finally:
            raw.close()

        total += len(chunk)

    if cols_for_copy:
        updates = ",\n".join([f"    {c} = EXCLUDED.{c}" for c in cols_for_copy if c != "data"])
        sql = UPSERT_TMPL.format(schema=SCHEMA, table=TABLE, stage=STAGE, cols=", ".join(cols_for_copy), updates=updates)
        with engine.begin() as con:
            con.execute(text(sql))
            con.execute(text(f"TRUNCATE TABLE {SCHEMA}.{STAGE};"))

    print(f"✅ Calendário carregado/atualizado: {total:,} linhas em {SCHEMA}.{TABLE}")

if __name__ == "__main__":
    main()
