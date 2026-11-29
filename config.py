"""Centralized configuration loaded from .env (never hardcode passwords)."""
import os

from dotenv import load_dotenv

load_dotenv()

# --- Neo4j ---
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# --- Ollama (local LLM) ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_THINK_MODEL = os.getenv("OLLAMA_THINK_MODEL", "qwen3:4b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_DIM = 768
OLLAMA_TIMEOUT_S = int(os.getenv("OLLAMA_TIMEOUT_S", "120"))   # Read timeout per chat call.
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")      # Keep models in memory.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))      # Fixed context = predictable RAM/speed.
OLLAMA_MAX_TOKENS = int(os.getenv("OLLAMA_MAX_TOKENS", "400")) # Hard cap on generated tokens.
OLLAMA_THINK_MAX_TOKENS = int(os.getenv("OLLAMA_THINK_MAX_TOKENS", "2500"))  # Thinking counts toward the cap.
OLLAMA_THINK_TIMEOUT_S = int(os.getenv("OLLAMA_THINK_TIMEOUT_S", "300"))     # Thinking calls are slower.

# --- Ingestion ---
ARXIV_CATEGORY = "cs.AI"                         # Fixed project scope.
MAX_PAPERS = int(os.getenv("MAX_PAPERS", "100"))
OPENALEX_EMAIL = os.getenv("OPENALEX_EMAIL", "")
OPENALEX_DELAY_S = 0.2                           # Polite delay between OpenAlex requests.

# --- GraphRAG ---
MAX_ROWS_FOR_LLM = 15      # Result rows passed to the LLM (small context window).
MAX_CHARS_PER_VALUE = 300  # Truncate long text values (e.g. abstracts).