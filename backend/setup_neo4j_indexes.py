"""Optional idempotent Neo4j 5.x index setup script for hybrid search.

Creates a FULLTEXT index on MedicalEntity(name) for fast fuzzy matching, and
optionally creates a 384-d cosine VECTOR index on MedicalEntity(embedding) when
--with-vector is passed.

Run manually when you are ready to build indexes on your Neo4j database:
    python backend/setup_neo4j_indexes.py
    python backend/setup_neo4j_indexes.py --with-vector
"""

import argparse
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

FULLTEXT_INDEX_NAME = "medical_entity_name_ft"
VECTOR_INDEX_NAME = "medical_entity_embedding_vec"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create optional Neo4j 5.x search indexes.")
    parser.add_argument(
        "--with-vector",
        action="store_true",
        help="Also create the 384-d cosine vector index on MedicalEntity.embedding (can take minutes on 1.1M nodes).",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        default=384,
        help="Embedding vector dimensions (default: 384 for all-MiniLM-L6-v2).",
    )
    args = parser.parse_args()

    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        raise SystemExit("NEO4J_PASSWORD environment variable is required.")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session() as session:
            print(f"Ensuring FULLTEXT index '{FULLTEXT_INDEX_NAME}' on :MedicalEntity(name)...")
            session.run(
                f"""
                CREATE FULLTEXT INDEX {FULLTEXT_INDEX_NAME} IF NOT EXISTS
                FOR (e:MedicalEntity)
                ON EACH [e.name]
                """
            ).consume()
            print("Fulltext index created/verified.")

            if args.with_vector:
                has_emb = session.run(
                    "MATCH (e:MedicalEntity) WHERE e.embedding IS NOT NULL RETURN count(e) AS c LIMIT 1"
                ).single()
                if not has_emb or has_emb["c"] == 0:
                    print("No MedicalEntity.embedding vectors found; skipping vector index.")
                else:
                    print(
                        f"Ensuring VECTOR index '{VECTOR_INDEX_NAME}' "
                        f"({args.dimensions}-d cosine) on :MedicalEntity(embedding)..."
                    )
                    session.run(
                        f"""
                        CREATE VECTOR INDEX {VECTOR_INDEX_NAME} IF NOT EXISTS
                        FOR (e:MedicalEntity)
                        ON (e.embedding)
                        OPTIONS {{
                            indexConfig: {{
                                `vector.dimensions`: {int(args.dimensions)},
                                `vector.similarity_function`: 'cosine'
                            }}
                        }}
                        """
                    ).consume()
                    print("Vector index created/verified. Check progress with: SHOW INDEXES;")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
