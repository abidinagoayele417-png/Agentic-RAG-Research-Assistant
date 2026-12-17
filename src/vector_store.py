
from qdrant_client import QdrantClient

from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding

from .config import (
    OLLAMA_BASE_URL,
    EMBEDDING_MODEL,
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION_NAME,
)


def load_vector_store():
    """
    Connect to the existing Qdrant Cloud collection.
    """

    if not QDRANT_URL or not QDRANT_API_KEY:
        raise ValueError(
            "QDRANT_URL or QDRANT_API_KEY is missing from .env"
        )

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=60
    )

    collection = client.get_collection(
        collection_name=QDRANT_COLLECTION_NAME
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=QDRANT_COLLECTION_NAME
    )

    return client, collection, vector_store


def load_vector_index():
    """
    Load the existing research vectors into LlamaIndex.
    Does not regenerate or upload embeddings.
    """

    embedding_model = OllamaEmbedding(
        model_name=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )

    Settings.embed_model = embedding_model

    _, collection, vector_store = load_vector_store()

    index = VectorStoreIndex.from_vector_store(
        vector_store,
        embed_model=embedding_model
    )

    return index, collection
