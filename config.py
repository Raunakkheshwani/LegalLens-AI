"""
Central config. Loads API keys from .env and defines shared constants.
Every other file in this project imports from here instead of
hardcoding values — so if you change a model or a folder path,
you only change it in one place.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # reads the .env file and loads it into the environment

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHROMA_DIR = "data/chroma_store"
RAW_DOCS_DIR = "data/raw_contracts"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 4

MAX_CRITIQUE_LOOPS = 2

# LangSmith tracing is picked up automatically via environment variables
# (LANGCHAIN_TRACING_V2, LANGCHAIN_API_KEY, LANGCHAIN_PROJECT) once .env is loaded.
# This just gives us a visible confirmation when the app starts.
import os as _os
if _os.getenv("LANGCHAIN_TRACING_V2") == "true":
    print(f"[LangSmith] Tracing enabled → project: {_os.getenv('LANGCHAIN_PROJECT')}")
else:
    print("[LangSmith] Tracing NOT enabled — check .env")



USE_HYBRID_SEARCH = True  # flip to False to fall back to pure semantic search

# Phase 2 / 2.1 active defaults (override via env to run legacy/v2 comparisons)
RAG_PROMPT_VARIANT = os.getenv("RAG_PROMPT_VARIANT", "grounded_v3")  # legacy | grounded_v2 | grounded_v3
RAG_CRITIC_VARIANT = os.getenv("RAG_CRITIC_VARIANT", "strict_v3")  # legacy | strict_v2 | strict_v3