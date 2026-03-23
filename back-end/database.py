import os
import psycopg
from decouple import config


def get_connection_string() -> str:
    host = config("DB_HOST", "localhost")
    port = config("DB_PORT", "5432")
    dbname = config("DB_NAME", "talentbridge")
    user = config("DB_USER", "postgres")
    password = config("DB_PASSWORD", "")
    return f"postgresql://{user}:{password}@{host}:{port}/{dbname}"

def get_connection_string_lang_chain() -> str:
    host = config("DB_HOST", "localhost")
    port = config("DB_PORT", "5432")
    dbname = config("DB_NAME", "talentbridge")
    user = config("DB_USER", "postgres")
    password = config("DB_PASSWORD", "")
    return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{dbname}"

def check_db() -> None:
    connection_string = get_connection_string()
    try:
        with psycopg.connect(connection_string, autocommit=True) as conn:
            cur = conn.cursor()
            cur.execute("SELECT version();")
            result = cur.fetchone()
            print(result)
            cur.close()
            conn.close()
    except Exception as e:
        print(f"pgvector setup warning: {e}")


