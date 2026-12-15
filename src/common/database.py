import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

url = os.getenv("DATABASE_URL", "").strip()
if not url:
    raise RuntimeError("DATABASE_URL absent from .env")

# Neon sometimes returns postgres:// — SQLAlchemy needs postgresql://
if url.startswith("postgres://"):
    url = url.replace("postgres://", "postgresql://", 1)

# Force the psycopg v3 driver
if url.startswith("postgresql://"):
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)

EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

# pool_pre_ping : Neon drops idle connections; ping avoids SSL errors on reuse.
# pool_recycle  : close stale pooled connections after 5 min.
engine = create_engine(url, pool_pre_ping=True, pool_recycle=300)


def init_db() -> None:
    """Create production, reference, and vector chunk tables on Neon without altering existing rows."""
    with engine.begin() as conn:
        # 1. Enable pgvector extension
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

        # 2. Production / API ingestion table (preserved untouched if already created)
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS ingested_documents (
                doc_id          TEXT PRIMARY KEY,
                source_dataset  TEXT NOT NULL,
                sub_category    TEXT,
                file_name       TEXT NOT NULL,
                file_format     TEXT NOT NULL,
                parse_method    TEXT NOT NULL,
                file_path       TEXT,
                raw_text        TEXT NOT NULL,
                clean_text      TEXT NOT NULL,
                doc_metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
                sections        JSONB NOT NULL DEFAULT '[]'::jsonb,
                category        TEXT,
                confidence      DOUBLE PRECISION,
                auto_route      BOOLEAN,
                status          TEXT NOT NULL DEFAULT 'ingested'
                    CHECK (status IN ('ingested','parsed','classified',
                                      'chunked','indexed','requires_review','failed')),
                created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ingested_category ON ingested_documents(category);"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ingested_status ON ingested_documents(status);"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ingested_source ON ingested_documents(source_dataset);"))

        # 3. Ground-truth reference corpus (812 curated documents from documents_final.db)
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS reference_documents (
                doc_id          TEXT PRIMARY KEY,
                source_dataset  TEXT NOT NULL,
                sub_category    TEXT,
                file_format     TEXT NOT NULL,
                parse_method    TEXT NOT NULL,
                file_path       TEXT,
                raw_text        TEXT NOT NULL,
                clean_text      TEXT NOT NULL,
                doc_metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
                sections        JSONB NOT NULL DEFAULT '[]'::jsonb,
                category        TEXT NOT NULL,
                split           TEXT,
                created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ref_category ON reference_documents(category);"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ref_split ON reference_documents(split);"))

        # 4. Granular chunks table with strict polymorphic Foreign Keys + ON DELETE CASCADE
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS document_chunks (
                chunk_id          TEXT PRIMARY KEY,
                corpus            TEXT NOT NULL CHECK (corpus IN ('reference', 'production')),
                ref_doc_id        TEXT REFERENCES reference_documents(doc_id) ON DELETE CASCADE,
                ingested_doc_id   TEXT REFERENCES ingested_documents(doc_id) ON DELETE CASCADE,
                chunk_index       INTEGER NOT NULL,
                chunk_type        TEXT NOT NULL,
                section_title     TEXT,
                page_start        INTEGER,
                page_end          INTEGER,
                chunk_token_count INTEGER NOT NULL,
                content           TEXT NOT NULL,
                chunk_metadata    JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding         vector({EMBEDDING_DIM}),
                embedding_model   TEXT,
                tsv               tsvector GENERATED ALWAYS AS (
                                      to_tsvector('english', coalesce(content, ''))
                                  ) STORED,
                created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CONSTRAINT chk_chunk_parent CHECK (
                    (corpus = 'reference'  AND ref_doc_id IS NOT NULL AND ingested_doc_id IS NULL) OR
                    (corpus = 'production' AND ingested_doc_id IS NOT NULL AND ref_doc_id IS NULL)
                )
            );
        """))
        # Partial unique indexes: NULL values in the opposite FK mean a regular
        # UNIQUE constraint would not detect duplicates. One partial index per corpus.
        conn.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_ref_chunks "
            "ON document_chunks (ref_doc_id, chunk_index) WHERE corpus = 'reference';"
        ))
        conn.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_prod_chunks "
            "ON document_chunks (ingested_doc_id, chunk_index) WHERE corpus = 'production';"
        ))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_chunks_ref_doc ON document_chunks(ref_doc_id);"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_chunks_ingested_doc ON document_chunks(ingested_doc_id);"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON document_chunks USING GIN(tsv);"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops);"
        ))


def show_tables() -> None:
    """Print the schema of all project tables on Neon."""
    with engine.connect() as conn:
        for tbl in ("ingested_documents", "reference_documents", "document_chunks"):
            rows = conn.execute(text("""
                SELECT column_name, udt_name, is_nullable
                FROM information_schema.columns
                WHERE table_name = :tbl
                ORDER BY ordinal_position;
            """), {"tbl": tbl}).all()
            print(f"\n{tbl} — {len(rows)} columns")
            for name, dtype, nullable in rows:
                flag = "NULL" if nullable == "YES" else "NOT NULL"
                print(f"  {name:<18} {dtype:<26} {flag}")


if __name__ == "__main__":
    init_db()
    show_tables()
    print(f"\nOK — Neon tables ready (EMBEDDING_DIM={EMBEDDING_DIM}).")