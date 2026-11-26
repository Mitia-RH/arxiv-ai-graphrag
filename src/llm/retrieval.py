"""Hybrid full-text and vector retrieval for papers."""
import logging
import re
from typing import Any

from neo4j.exceptions import Neo4jError

from src.llm.llm_client import embed

logger = logging.getLogger(__name__)

_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')

FULL_TEXT_QUERY = """
    CALL db.index.fulltext.queryNodes('paper_text', $q)
    YIELD node
    WHERE node.stub = false
    RETURN node.arxiv_id AS arxiv_id
    LIMIT $k
"""

VECTOR_QUERY = """
    CALL db.index.vector.queryNodes('paper_embedding', $k, $v)
    YIELD node
    WHERE node.stub = false
    RETURN node.arxiv_id AS arxiv_id
"""

DETAILS_QUERY = """
    UNWIND $ids AS id
    MATCH (p:Paper {arxiv_id: id})
    WHERE p.stub = false
    OPTIONAL MATCH (a:Author)-[:WROTE]->(p)
    WITH p, collect(DISTINCT a.name)[0..4] AS authors
    OPTIONAL MATCH (p)-[:CITES]->(ref:Paper)
    WHERE ref.stub = false
    WITH p, authors, count(DISTINCT ref) AS num_references
    OPTIONAL MATCH (citing:Paper)-[:CITES]->(p)
    WHERE citing.stub = false
    RETURN p.arxiv_id AS arxiv_id,
           p.title AS title,
           p.url AS url,
           p.published_date AS published_date,
           authors,
           p.citation_count AS citation_count,
           num_references,
           count(DISTINCT citing) AS num_citing_papers
"""


def escape_lucene(text: str) -> str:
    """Escape Lucene special characters for a plain keyword query."""
    return _LUCENE_SPECIAL.sub(r"\\\1", text)


def rrf_merge(rankings: list[list[str]], k: int) -> list[str]:
    """Merge ranked lists using reciprocal rank fusion."""
    if k <= 0:
        return []

    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (60 + rank)
            first_seen.setdefault(item, len(first_seen))

    return sorted(scores, key=lambda item: (-scores[item], first_seen[item]))[:k]


def _full_text_ids(client: Any, keywords: str, k: int) -> list[str]:
    try:
        rows = client.run_read(FULL_TEXT_QUERY, q=keywords, k=k)
    except Neo4jError:  # The model's Lucene syntax was invalid: retry as plain keywords.
        rows = client.run_read(FULL_TEXT_QUERY, q=escape_lucene(keywords), k=k)
    return [row["arxiv_id"] for row in rows]


def _vector_ids(client: Any, question_en: str, k: int) -> list[str]:
    """Semantic search; returns nothing when embeddings are unavailable."""
    try:
        rows = client.run_read(VECTOR_QUERY, k=k, v=embed(question_en))
    except Exception as error:
        logger.warning("Vector search skipped: %s", error)
        return []
    return [row["arxiv_id"] for row in rows]


def hybrid_search(
    client: Any, keywords: str, question_en: str, k: int = 10
) -> list[dict]:
    """Search papers by full text and (when available) vector similarity."""
    rankings = [_full_text_ids(client, keywords, k), _vector_ids(client, question_en, k)]
    merged_ids = rrf_merge([ranking for ranking in rankings if ranking], k)
    if not merged_ids:
        return []

    rows = client.run_read(DETAILS_QUERY, ids=merged_ids)
    rows_by_id = {row["arxiv_id"]: row for row in rows}
    return [rows_by_id[arxiv_id] for arxiv_id in merged_ids if arxiv_id in rows_by_id]