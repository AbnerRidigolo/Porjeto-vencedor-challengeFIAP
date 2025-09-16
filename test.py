import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
USER = os.getenv("POSTGRES_USER")
PWD  = os.getenv("POSTGRES_PASSWORD")
HOST = os.getenv("POSTGRES_HOST")
PORT = os.getenv("POSTGRES_PORT", "5432")
DB   = os.getenv("POSTGRES_DB")

# Supabase self-hosted (sem TLS por padrão): desabilite SSL
engine = create_engine(f"postgresql+psycopg2://{USER}:{PWD}@{HOST}:{PORT}/{DB}?sslmode=disable", pool_pre_ping=True)

with engine.connect() as con:
    print(con.execute(text("SELECT version();")).scalar())
    print("OK conectado!")
