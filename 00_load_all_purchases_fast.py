# load_all_purchases_fast.py
import os
import io
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# ====== CONFIG ======
CSV_PATH = "/home/lucas/Projetos/Projeto_Clickbus/data/raw/bruto.csv"
SCHEMA = "public"
TABLE = "purchases"
STAGING = f"{TABLE}_staging"
CHUNKSIZE = 200_000  # ajuste conforme RAM/CSV
# ====================

# Colunas esperadas no CSV
CSV_COLS = [
    "nk_ota_localizer_id","fk_contact","date_purchase","time_purchase",
    "place_origin_departure","place_destination_departure",
    "place_origin_return","place_destination_return",
    "fk_departure_ota_bus_company","fk_return_ota_bus_company",
    "gmv_success","total_tickets_quantity_success"
]

# Ordem/colunas finais na tabela
DB_COLS = CSV_COLS + ["datetime_compra"]

def to_null_sent(x: object) -> object:
    s = str(x).strip()
    return np.nan if s in {"", "0", "1", "nan", "None"} else s

def preprocess_chunk(df: pd.DataFrame) -> pd.DataFrame:
    # Garante colunas e trims
    missing = [c for c in CSV_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(f"Colunas ausentes no CSV: {missing}")

    for c in [
        "nk_ota_localizer_id","fk_contact","date_purchase","time_purchase",
        "place_origin_departure","place_destination_departure",
        "place_origin_return","place_destination_return",
        "fk_departure_ota_bus_company","fk_return_ota_bus_company",
    ]:
        df[c] = df[c].astype(str).str.strip()

    # tipos numéricos
    df["gmv_success"] = pd.to_numeric(df["gmv_success"], errors="coerce")
    df["total_tickets_quantity_success"] = pd.to_numeric(
        df["total_tickets_quantity_success"], errors="coerce"
    ).astype("Int64")

    # sentinelas de retorno -> NULL
    for c in ["place_origin_return","place_destination_return","fk_return_ota_bus_company"]:
        df[c] = df[c].map(to_null_sent)

    # datetime_compra
    df["datetime_compra"] = pd.to_datetime(
        (df["date_purchase"].str.strip() + " " + df["time_purchase"].str.strip()),
        errors="coerce"
    )

    # reordena para bater com DB_COLS
    return df.reindex(columns=DB_COLS)

def main():
    load_dotenv()
    USER = os.getenv("POSTGRES_USER")
    PWD  = os.getenv("POSTGRES_PASSWORD")
    HOST = os.getenv("POSTGRES_HOST")
    PORT = os.getenv("POSTGRES_PORT", "5432")
    DB   = os.getenv("POSTGRES_DB")

    if not all([USER, PWD, HOST, DB]):
        raise RuntimeError("Faltam variáveis no .env (POSTGRES_*).")

    engine = create_engine(
        f"postgresql+psycopg2://{USER}:{PWD}@{HOST}:{PORT}/{DB}?sslmode=disable",
        pool_pre_ping=True
    )

    print(f"📥 Lendo (em chunks) de: {CSV_PATH}")

    # 1) Garante tabela alvo com UNIQUE + índices úteis
    with engine.begin() as con:
        con.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {SCHEMA}.{TABLE} (
            id BIGSERIAL PRIMARY KEY,
            nk_ota_localizer_id TEXT UNIQUE,
            fk_contact TEXT,
            date_purchase TEXT,
            time_purchase TEXT,
            place_origin_departure TEXT,
            place_destination_departure TEXT,
            place_origin_return TEXT,
            place_destination_return TEXT,
            fk_departure_ota_bus_company TEXT,
            fk_return_ota_bus_company TEXT,
            gmv_success DOUBLE PRECISION,
            total_tickets_quantity_success INTEGER,
            datetime_compra TIMESTAMP
        );
        """))
        con.execute(text(f"""
        CREATE INDEX IF NOT EXISTS ix_{TABLE}_fk_contact ON {SCHEMA}.{TABLE}(fk_contact);
        CREATE INDEX IF NOT EXISTS ix_{TABLE}_dt ON {SCHEMA}.{TABLE}(datetime_compra);
        """))

    # 2) Cria/limpa staging (mesma estrutura, sem UNIQUE)
    with engine.begin() as con:
        con.execute(text(f"DROP TABLE IF EXISTS {SCHEMA}.{STAGING};"))
        con.execute(text(f"CREATE TABLE {SCHEMA}.{STAGING} (LIKE {SCHEMA}.{TABLE} INCLUDING ALL);"))
        # remove unique da staging, se herdado
        con.execute(text(f"ALTER TABLE {SCHEMA}.{STAGING} DROP CONSTRAINT IF EXISTS {STAGING}_nk_ota_localizer_id_key;"))

    # 3) COPY por chunks
    total_rows = 0
    reader = pd.read_csv(CSV_PATH, usecols=CSV_COLS, chunksize=CHUNKSIZE)

    for i, chunk in enumerate(reader, start=1):
        chunk = preprocess_chunk(chunk)

        # converte chunk em CSV no buffer (somente colunas DB_COLS)
        buf = io.StringIO()
        chunk.to_csv(buf, index=False, header=False)
        buf.seek(0)

        # COPY para staging
        raw = engine.raw_connection()
        try:
            cur = raw.cursor()
            cur.copy_expert(
                f"""COPY {SCHEMA}.{STAGING} ({", ".join(DB_COLS)})
                    FROM STDIN WITH (FORMAT CSV)""",
                buf
            )
            raw.commit()
            cur.close()
        finally:
            raw.close()

        total_rows += len(chunk)
        print(f"  ✅ Chunk {i} carregado na staging (+{len(chunk):,} linhas; total={total_rows:,})")

    # 4) UPSERT staging -> final (evita duplicatas por nk_ota_localizer_id)
    with engine.begin() as con:
        con.execute(text(f"""
        INSERT INTO {SCHEMA}.{TABLE} ({", ".join(DB_COLS)})
        SELECT {", ".join(DB_COLS)} FROM {SCHEMA}.{STAGING}
        ON CONFLICT (nk_ota_localizer_id) DO NOTHING;
        """))
        # limpeza staging (opcional)
        con.execute(text(f"TRUNCATE TABLE {SCHEMA}.{STAGING};"))

    # 5) Estatísticas
    with engine.connect() as con:
        tot = con.execute(text(f"SELECT count(*) FROM {SCHEMA}.{TABLE};")).scalar()
        dt_min, dt_max = con.execute(
            text(f"SELECT min(datetime_compra), max(datetime_compra) FROM {SCHEMA}.{TABLE};")
        ).one()
    print(f"🏁 Finalizado. Linhas totais em {SCHEMA}.{TABLE}: {tot:,}")
    print(f"    Janela temporal: {dt_min} → {dt_max}")

if __name__ == "__main__":
    main()
