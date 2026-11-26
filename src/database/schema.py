"""Neo4j constraints and indexes. `IF NOT EXISTS` makes this safe to run repeatedly."""
import logging

import config
from src.database.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)

CONSTRAINTS = [
    "CREATE CONSTRAINT paper_arxiv_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.arxiv_id IS UNIQUE",
    "CREATE CONSTRAINT author_name IF NOT EXISTS FOR (a:Author) REQUIRE a.name IS UNIQUE",
    "CREATE CONSTRAINT category_code IF NOT EXISTS FOR (c:Category) REQUIRE c.code IS UNIQUE",
]

INDEXES = [
    "CREATE FULLTEXT INDEX paper_text IF NOT EXISTS FOR (p:Paper) ON EACH [p.title, p.abstract]",
    "CREATE INDEX paper_date IF NOT EXISTS FOR (p:Paper) ON (p.published_date)",
    "CREATE INDEX paper_citations IF NOT EXISTS FOR (p:Paper) ON (p.citation_count)",
    (
        "CREATE VECTOR INDEX paper_embedding IF NOT EXISTS FOR (p:Paper) ON (p.embedding) "
        "OPTIONS {indexConfig: {`vector.dimensions`: %d, "
        "`vector.similarity_function`: 'cosine'}}" % config.EMBED_DIM
    ),
]


def create_schema(client: Neo4jClient) -> None:
    for statement in CONSTRAINTS + INDEXES:
        client.run_write(statement)
    logger.info("Verified %d constraints and %d indexes.", len(CONSTRAINTS), len(INDEXES))