# upload_purchases_enriched.py  (versão low-RAM)
import os, io, math, gc
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import pyarrow.parquet as pq

# ================== CONFIG ==================
DATA_PROCESSED   = Path("/home/lucas/Projetos/Projeto_Clickbus/data/processed")
PARQUET_ENRICHED = DATA_PROCESSED / "purchases_enriched.parquet"

SCHEMA = "public"
TABLE  = "purchases_enriched"
STAGE  = f"{TABLE}_staging"

# tamanho do sub-lote (linhas) — pode ajustar via env ROW_BATCH
ROW_BATCH = int(os.getenv("ROW_BATCH", "100000"))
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

def _copy_dataframe_chunked(conn_raw, df: pd.DataFrame, table_fullname: str, cols: list[str], rows_per_chunk: int):
    """Envia o DataFrame em sub-lotes pequenos para reduzir uso de RAM."""
    cur = conn_raw.cursor()
    sql = f"COPY {table_fullname} ({', '.join(cols)}) FROM STDIN WITH (FORMAT CSV, NULL '')"
    n = len(df)
    for start in range(0, n, rows_per_chunk):
        end = min(start + rows_per_chunk, n)
        sub = df.iloc[start:end]

        buf = io.StringIO()
        sub.replace({np.nan: None}).to_csv(buf, index=False, header=False, na_rep="")
        buf.seek(0)
        cur.copy_expert(sql, buf)

        # libera memória do sub-lote
        del sub, buf
        gc.collect()

    conn_raw.commit()
    cur.close()

def _read_parquet_in_chunks(parquet_path: Path):
    pf = pq.ParquetFile(parquet_path)
    for i in range(pf.num_row_groups):
        table = pf.read_row_group(i)
        try:
            yield i, pf.num_row_groups, table.to_pandas(use_pandas_metadata=True)
        except TypeError:
            yield i, pf.num_row_groups, table.to_pandas()

# --- esquema flexível / tolerante ---
PUR_REQUIRED = [
    "id_compra","id_cliente","datetime_compra",
    "vl_total_compra","vl_passagem","qtd_passagens","flag_tem_retorno",
]

PUR_COMMON_TEXT = [
    "id_viacao_ida","id_viacao_retorno",
    "local_origem_ida","local_destino_ida",
    "local_origem_retorno","local_destino_retorno",
    "estacao_ano","feriado_nome",
]

PUR_OPTIONAL_FLAGS_INT = [
    "flag_fim_semana",
    "feriado_dia","feriado_vespera","feriado_posterior","feriado_prolongado",
    "temporada_natal_ano_novo","temporada_sao_joao","temporada_ferias_escolares","temporada_carnaval",
    "dias_ate_prox_fim_semana","dias_ate_prox_feriado",
]

PUR_DB_COLS = [
    "id_compra","id_cliente","id_viacao_ida","id_viacao_retorno",
    "local_origem_ida","local_destino_ida","local_origem_retorno","local_destino_retorno",
    "dt_compra","hs_compra","datetime_compra","dt_ano","dt_mes","dt_dia",
    "vl_total_compra","vl_passagem","qtd_passagens","flag_tem_retorno",
    "estacao_ano",
    "feriado_dia","feriado_nome","feriado_vespera","feriado_posterior","feriado_prolongado",
    "temporada_natal_ano_novo","temporada_sao_joao","temporada_ferias_escolares","temporada_carnaval",
    "flag_fim_semana","dias_ate_prox_fim_semana","dias_ate_prox_feriado",
]

def cast_purchases(df: pd.DataFrame) -> pd.DataFrame:
    miss_req = [c for c in PUR_REQUIRED if c not in df.columns]
    if miss_req:
        raise RuntimeError(f"[purchases_enriched] Faltam colunas obrigatórias: {miss_req}")

    # criar opcionais ausentes
    for c in PUR_COMMON_TEXT:
        if c not in df.columns:
            df[c] = pd.Series([None]*len(df), dtype="string")

    if "dt_compra" not in df.columns: df["dt_compra"] = pd.NaT
    if "hs_compra" not in df.columns: df["hs_compra"] = pd.NA
    for c in ["dt_ano","dt_mes","dt_dia"]:
        if c not in df.columns:
            df[c] = pd.Series([pd.NA]*len(df), dtype="Int64")

    for c in PUR_OPTIONAL_FLAGS_INT:
        if c not in df.columns:
            df[c] = pd.Series([pd.NA]*len(df), dtype="Int64")

    # dtypes
    txt = [
        "id_compra","id_cliente","id_viacao_ida","id_viacao_retorno",
        "local_origem_ida","local_destino_ida","local_origem_retorno","local_destino_retorno",
        "estacao_ano","feriado_nome"
    ]
    df[txt] = df[txt].astype("string")

    df["dt_compra"] = pd.to_datetime(df["dt_compra"], errors="coerce").dt.date
    df["datetime_compra"] = pd.to_datetime(df["datetime_compra"], errors="coerce")
    df["hs_compra"] = df["hs_compra"].apply(
        lambda t: t.strftime("%H:%M:%S") if hasattr(t, "strftime")
        else (str(t).strip() if pd.notna(t) and str(t).strip().lower() not in {"nan","nat","none",""} else None)
    )

    for c in ["dt_ano","dt_mes","dt_dia","qtd_passagens","flag_tem_retorno"] + PUR_OPTIONAL_FLAGS_INT:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")

    for c in ["vl_total_compra","vl_passagem"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    if "data" in df.columns:
        df = df.drop(columns=["data"])

    # alinhar ordem (apenas as existentes)
    final_cols = [c for c in PUR_DB_COLS if c in df.columns]
    return df.reindex(columns=final_cols)

DDL = f"""
CREATE TABLE IF NOT EXISTS {SCHEMA}.{TABLE} (
    id BIGSERIAL PRIMARY KEY,
    id_compra TEXT UNIQUE,
    id_cliente TEXT,
    id_viacao_ida TEXT,
    id_viacao_retorno TEXT,
    local_origem_ida TEXT,
    local_destino_ida TEXT,
    local_origem_retorno TEXT,
    local_destino_retorno TEXT,
    dt_compra DATE,
    hs_compra TIME,
    datetime_compra TIMESTAMP,
    dt_ano INTEGER,
    dt_mes INTEGER,
    dt_dia INTEGER,
    vl_total_compra DOUBLE PRECISION,
    vl_passagem DOUBLE PRECISION,
    qtd_passagens INTEGER,
    flag_tem_retorno SMALLINT,
    estacao_ano TEXT,
    feriado_dia SMALLINT,
    feriado_nome TEXT,
    feriado_vespera SMALLINT,
    feriado_posterior SMALLINT,
    feriado_prolongado SMALLINT,
    temporada_natal_ano_novo SMALLINT,
    temporada_sao_joao SMALLINT,
    temporada_ferias_escolares SMALLINT,
    temporada_carnaval SMALLINT,
    flag_fim_semana SMALLINT,
    dias_ate_prox_fim_semana SMALLINT,
    dias_ate_prox_feriado SMALLINT
);
"""

DDL_INDEXES = f"""
CREATE INDEX IF NOT EXISTS ix_{TABLE}_cliente ON {SCHEMA}.{TABLE}(id_cliente);
CREATE INDEX IF NOT EXISTS ix_{TABLE}_dt ON {SCHEMA}.{TABLE}(datetime_compra);
CREATE INDEX IF NOT EXISTS ix_{TABLE}_ano_mes ON {SCHEMA}.{TABLE}(dt_ano, dt_mes);
"""

UPSERT = f"""
INSERT INTO {SCHEMA}.{TABLE} ({", ".join(PUR_DB_COLS)})
SELECT {", ".join(PUR_DB_COLS)} FROM {SCHEMA}.{STAGE}
ON CONFLICT (id_compra) DO UPDATE SET
    id_cliente = EXCLUDED.id_cliente,
    id_viacao_ida = EXCLUDED.id_viacao_ida,
    id_viacao_retorno = EXCLUDED.id_viacao_retorno,
    local_origem_ida = EXCLUDED.local_origem_ida,
    local_destino_ida = EXCLUDED.local_destino_ida,
    local_origem_retorno = EXCLUDED.local_origem_retorno,
    local_destino_retorno = EXCLUDED.local_destino_retorno,
    dt_compra = EXCLUDED.dt_compra,
    hs_compra = EXCLUDED.hs_compra,
    datetime_compra = EXCLUDED.datetime_compra,
    dt_ano = EXCLUDED.dt_ano,
    dt_mes = EXCLUDED.dt_mes,
    dt_dia = EXCLUDED.dt_dia,
    vl_total_compra = EXCLUDED.vl_total_compra,
    vl_passagem = EXCLUDED.vl_passagem,
    qtd_passagens = EXCLUDED.qtd_passagens,
    flag_tem_retorno = EXCLUDED.flag_tem_retorno,
    estacao_ano = EXCLUDED.estacao_ano,
    feriado_dia = EXCLUDED.feriado_dia,
    feriado_nome = EXCLUDED.feriado_nome,
    feriado_vespera = EXCLUDED.feriado_vespera,
    feriado_posterior = EXCLUDED.feriado_posterior,
    feriado_prolongado = EXCLUDED.feriado_prolongado,
    temporada_natal_ano_novo = EXCLUDED.temporada_natal_ano_novo,
    temporada_sao_joao = EXCLUDED.temporada_sao_joao,
    temporada_ferias_escolares = EXCLUDED.temporada_ferias_escolares,
    temporada_carnaval = EXCLUDED.temporada_carnaval,
    flag_fim_semana = EXCLUDED.flag_fim_semana,
    dias_ate_prox_fim_semana = EXCLUDED.dias_ate_prox_fim_semana,
    dias_ate_prox_feriado = EXCLUDED.dias_ate_prox_feriado;
"""

def main():
    if not PARQUET_ENRICHED.exists():
        raise FileNotFoundError(f"Parquet não encontrado: {PARQUET_ENRICHED}")

    engine = _engine_from_env()

    with engine.begin() as con:
        con.execute(text(DDL))
        con.execute(text(DDL_INDEXES))
        con.execute(text(f"DROP TABLE IF EXISTS {SCHEMA}.{STAGE};"))
        con.execute(text(f"CREATE TABLE {SCHEMA}.{STAGE} (LIKE {SCHEMA}.{TABLE} INCLUDING ALL);"))
        con.execute(text(f"ALTER TABLE {SCHEMA}.{STAGE} DROP CONSTRAINT IF EXISTS {STAGE}_id_compra_key;"))

    total = 0
    for i, nrg, chunk in _read_parquet_in_chunks(PARQUET_ENRICHED):
        if "id" in chunk.columns:
            chunk = chunk.drop(columns=["id"])
        chunk = cast_purchases(chunk)

        cols = [c for c in PUR_DB_COLS if c in chunk.columns]
        raw = engine.raw_connection()
        try:
            _copy_dataframe_chunked(raw, chunk[cols], f"{SCHEMA}.{STAGE}", cols, rows_per_chunk=ROW_BATCH)
        finally:
            raw.close()

        total += len(chunk)
        # libera memória do row-group
        del chunk
        gc.collect()
        print(f"  ✅ Row-group {i+1}/{nrg} inserido (acum: {total:,} linhas)")

    with engine.begin() as con:
        con.execute(text(UPSERT))
        con.execute(text(f"TRUNCATE TABLE {SCHEMA}.{STAGE};"))

    print(f"✅ Purchases carregado/atualizado: {total:,} linhas em {SCHEMA}.{TABLE}")

if __name__ == "__main__":
    main()
