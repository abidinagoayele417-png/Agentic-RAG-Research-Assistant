
import os
import chromadb
from dotenv import load_dotenv
from qdrant_client import QdrantClient

from src.config import CHROMA_DB_DIR, COLLECTION_NAME

load_dotenv()

print("\n========== CHROMA DATABASE ==========")

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_DIR)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print("Collection:", COLLECTION_NAME)
print("Total stored chunks:", collection.count())

sample = collection.get(
    limit=2,
    include=["documents", "metadatas", "embeddings"]
)

if sample["embeddings"] is not None and len(sample["embeddings"]):
    print("Embedding dimension:", len(sample["embeddings"][0]))

if sample["metadatas"]:
    print("Sample metadata:", sample["metadatas"][0])

print("\n========== QDRANT CLOUD ==========")

url = os.getenv("QDRANT_URL")
api_key = os.getenv("QDRANT_API_KEY")

if not url or not api_key:
    print("Missing QDRANT_URL or QDRANT_API_KEY in .env")
else:
    client = QdrantClient(
        url=url,
        api_key=api_key
    )

    print("Connection successful!")

    collections = client.get_collections()

    for item in collections.collections:
        info = client.get_collection(item.name)

        print("\nCollection:", item.name)
        print("Points:", info.points_count)
        print("Vector configuration:", info.config.params.vectors)
