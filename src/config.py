
from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

CHROMA_DB_DIR = PROCESSED_DATA_DIR / "chroma_db"

# ChromaDB collection
COLLECTION_NAME = "research_papers"

# Ollama configuration
OLLAMA_BASE_URL = "http://localhost:11434"

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:1.5b"

# Retrieval configuration
DEFAULT_TOP_K = 3
MAX_TOP_K = 10

# Model configuration
REQUEST_TIMEOUT = 600.0
CONTEXT_WINDOW = 2048


LLM_MODEL = "qwen2.5:1.5b"
REQUEST_TIMEOUT = 600.0
CONTEXT_WINDOW = 2048


import os
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION_NAME = "research_papers_768"