"""GraphRAG: question -> (Cypher | hybrid search) -> Neo4j -> generated answer.

Each step is visible, and the generated query is always returned for transparency.
"""
import json
import logging
import re
from typing import Any
import requests

import config
from src.llm.llm_client import chat
from src.llm.retrieval import (
    DETAILS_QUERY, FULL_TEXT_QUERY, VECTOR_QUERY, hybrid_search,
)

logger = logging.getLogger(__name__)

MAX_CYPHER_ATTEMPTS = 2  # First try + one automatic correction.

CYPHER_SYSTEM_PROMPT = """Generate read-only Cypher queries for Neo4j.
Respond ONLY with the query, without explanations or code fences.

Schema:
(:Author {name})-[:WROTE]->(:Paper {arxiv_id, title, abstract, published_date, url, citation_count, stub})
(:Paper)-[:BELONGS_TO]->(:Category {code})
(:Paper)-[:CITES]->(:Paper)

Rules:
- Titles and abstracts are in ENGLISH: search with toLower(...) CONTAINS 'lowercase english term'.
- Use the singular form and the shortest useful term (for example, 'llm', not 'llms').
- When a concept has common synonyms or abbreviations, search each term in both the title and abstract and combine all matches with OR (for example, 'large language model' OR 'llm').
- stub=true means the paper is a cited reference only (no abstract). For full papers, use WHERE p.stub = false.
- Always end with LIMIT 10 (or fewer).
- Always return p.title and p.url when returning papers.

Examples:
Question: Which papers are cited the most?
MATCH (p:Paper)<-[:CITES]-(c:Paper) RETURN p.title AS title, p.url AS url, count(c) AS citation_count ORDER BY citation_count DESC LIMIT 10

Question: Which papers discuss reinforcement learning?
MATCH (p:Paper) WHERE p.stub = false AND (toLower(p.title) CONTAINS 'reinforcement learning' OR toLower(p.abstract) CONTAINS 'reinforcement learning') RETURN p.title AS title, p.url AS url, p.published_date AS date ORDER BY date DESC LIMIT 10

Question: Which authors have written the most papers?
MATCH (a:Author)-[:WROTE]->(p:Paper) RETURN a.name AS author, count(p) AS paper_count ORDER BY paper_count DESC LIMIT 10

Question: Who are the co-authors of an author?
MATCH (a:Author)-[:WROTE]->(p:Paper)<-[:WROTE]-(coauthor:Author) WHERE toLower(a.name) CONTAINS 'author name' AND coauthor <> a RETURN DISTINCT coauthor.name AS coauthor ORDER BY coauthor LIMIT 10

Question: Which papers were written by an author?
MATCH (a:Author)-[:WROTE]->(p:Paper) WHERE toLower(a.name) CONTAINS 'author name' AND p.stub = false RETURN p.title AS title, p.url AS url, p.published_date AS date ORDER BY date DESC LIMIT 10

Question: How many papers were published each year?
MATCH (p:Paper) WHERE p.stub = false AND p.published_date IS NOT NULL RETURN substring(p.published_date, 0, 4) AS year, count(p) AS paper_count ORDER BY year DESC LIMIT 10
"""

ANSWER_SYSTEM_PROMPT = """You are a scientific research assistant. The user may write in any language.
Respond in the user's language, in a few sentences, using ONLY the provided results.
Cite paper titles and arXiv links.
If there are no results, simply say that no papers were found."""

CLASSIFY_SYSTEM_PROMPT = """Classify the question with exactly ONE word:
- structural: questions about graph structure or statistics, such as top authors, most cited papers,
  counts, or who cites whom
- topical: questions about papers on a subject or research topic
Reply only with structural or topical."""

SEARCH_TERMS_SYSTEM_PROMPT = """Prepare a search for scientific papers.
Return only a JSON object with string fields "keywords" and "question_en".
"keywords" must be an English Lucene query with useful synonyms joined by OR.
"question_en" must be the user's question translated into English."""

FORBIDDEN = re.compile(
    r"\b(CREATE|DELETE|DETACH|SET|MERGE|REMOVE|DROP|LOAD|FOREACH|CALL)\b", re.IGNORECASE
)


def clean_cypher(raw: str) -> str:
    """Extract the query from the model's response (code fences, preface, trailing ';')."""
    text = re.sub(r"```(?:[a-zA-Z0-9_+-]+)?", "", raw).strip()
    text = re.sub(r";\s*$", "", text).strip()
    query_start = re.search(r"\b(?:OPTIONAL\s+MATCH|MATCH|WITH)\b", text, flags=re.IGNORECASE)
    return text[query_start.start():].strip() if query_start else text


def is_read_only(cypher: str) -> bool:
    """Return whether the query is a simple read (MATCH ... RETURN) with no write keywords."""
    # Strip string literals so a title containing 'set' is not incorrectly rejected.
    without_strings = re.sub(r"'[^']*'|\"[^\"]*\"", "''", cypher)
    starts_ok = re.match(r"\s*(MATCH|OPTIONAL\s+MATCH|WITH)\b", without_strings, re.IGNORECASE)
    return bool(starts_ok) and not FORBIDDEN.search(without_strings) and ";" not in without_strings


def _shrink(rows: list[dict]) -> str:
    """Shrink results to fit the model's small context window."""
    max_chars = config.MAX_CHARS_PER_VALUE
    small = [
        {key: value[:max_chars] if isinstance(value, str) else value for key, value in row.items()}
        for row in rows[:config.MAX_ROWS_FOR_LLM]
    ]
    return json.dumps(small, ensure_ascii=False, default=str)


def classify_question(question: str) -> str:
    """Choose structural graph queries or topical paper retrieval."""
    answer = chat(CLASSIFY_SYSTEM_PROMPT, f"Question: {question}").strip().lower()
    return answer if answer in {"structural", "topical"} else "topical"


def extract_search_terms(question: str) -> dict[str, str]:
    """Extract English Lucene keywords and an English translation of the question."""
    fallback = {"keywords": question, "question_en": question}
    text = chat(SEARCH_TERMS_SYSTEM_PROMPT, f"Question: {question}")
    start = text.find("{")
    if start < 0:
        return fallback
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return fallback
    is_valid = isinstance(parsed, dict) and all(
        isinstance(parsed.get(key), str) and parsed[key].strip() for key in fallback
    )
    return {key: parsed[key] for key in fallback} if is_valid else fallback


def _generate_answer(question: str, rows: list[dict]) -> str:
    return chat(ANSWER_SYSTEM_PROMPT, f"Question: {question}\nResults: {_shrink(rows)}")


def _text_to_cypher(client: Any, question: str) -> tuple[str, list[dict], str | None]:
    """Generate and run a read-only query, retrying once on a Cypher error.

    Returns (cypher, rows, error).
    """
    prompt = f"Question: {question}"
    last_error = ""
    for attempt in range(1, MAX_CYPHER_ATTEMPTS + 1):
        cypher = clean_cypher(chat(CYPHER_SYSTEM_PROMPT, prompt))
        if not is_read_only(cypher):
            return cypher, [], "Query rejected: it is not read-only."
        try:
            return cypher, client.run_read(cypher), None
        except Exception as error:
            last_error = str(error)
            logger.warning("Invalid Cypher (attempt %d): %s", attempt, last_error)
            prompt = (f"Question: {question}\nPrevious query: {cypher}\n"
                      f"Neo4j error: {last_error}\nFix the query.")
    return cypher, [], f"Invalid Cypher after {MAX_CYPHER_ATTEMPTS} attempts: {last_error}"


def _answer_with_topical_search(
    client: Any, question: str, result: dict[str, Any]
) -> dict[str, Any]:
    terms = extract_search_terms(question)
    rows = hybrid_search(client, terms["keywords"], terms["question_en"])
    result.update(
        route="topical",
        cypher=(
            "Hybrid: full-text + vector\n"
            f"Keywords: {terms['keywords']}\n"
            f"Question (English): {terms['question_en']}\n\n"
            "// 1. Full-text search (params: $q = keywords, $k = 10)\n"
            f"{FULL_TEXT_QUERY.strip()}\n\n"
            "// 2. Vector search (params: $v = embedding of the question)\n"
            f"{VECTOR_QUERY.strip()}\n\n"
            "// 3. Merge with reciprocal rank fusion in Python, then load details\n"
            f"{DETAILS_QUERY.strip()}"
        ),
        rows=rows,
        answer=_generate_answer(question, rows),
    )
    return result


def _plain_answer(rows: list[dict]) -> str:
    """Readable fallback when the model cannot write the answer."""
    if not rows:
        return "No papers were found."
    lines = [
        "- " + ", ".join(f"{key}: {value}" for key, value in row.items() if value is not None)
        for row in rows[:config.MAX_ROWS_FOR_LLM]
    ]
    return "The language model did not respond in time. Raw results:\n" + "\n".join(lines)

def _generate_answer(question: str, rows: list[dict]) -> str:
    try:
        return chat(ANSWER_SYSTEM_PROMPT, f"Question: {question}\nResults: {_shrink(rows)}")
    except requests.RequestException as error:
        logger.warning("Answer generation failed (%s); showing raw results.", error)
        return _plain_answer(rows)


def ask(client: Any, question: str) -> dict[str, Any]:
    """Ask the graph a question and return {answer, cypher, rows, error, route}."""
    result: dict[str, Any] = {
        "answer": "",
        "cypher": "",
        "rows": [],
        "error": None,
        "route": classify_question(question),
    }

    if result["route"] == "structural":
        cypher, rows, error = _text_to_cypher(client, question)
        if rows and not error:
            result.update(cypher=cypher, rows=rows, answer=_generate_answer(question, rows))
            return result
        logger.info("Structural route unusable (%s); falling back to topical.", error or "no rows")

    return _answer_with_topical_search(client, question, result)